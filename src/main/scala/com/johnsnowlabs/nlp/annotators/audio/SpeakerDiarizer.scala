/*
 * Copyright 2017-2024 John Snow Labs
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.johnsnowlabs.nlp.annotators.audio

import com.johnsnowlabs.ml.ai.{DiarizationOptions, SpeakerDiarization, Whisper}
import com.johnsnowlabs.ml.ai.util.Diarization.{AudioResampler, ClusterState, SpeakerClustering}
import com.johnsnowlabs.ml.ai.util.Generation.GenerationConfig
import com.johnsnowlabs.ml.onnx.OnnxWrapper.EncoderDecoderWrappers
import com.johnsnowlabs.ml.onnx.{OnnxWrapper, ReadOnnxModel, WriteOnnxModel}
import com.johnsnowlabs.ml.util.LoadExternalModel.{modelSanityCheck, notSupportedEngineError}
import com.johnsnowlabs.ml.util.ONNX
import com.johnsnowlabs.nlp._
import com.johnsnowlabs.nlp.annotators.audio.feature_extractor.WhisperPreprocessor
import com.johnsnowlabs.nlp.serialization.{MapFeature, StructFeature}
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.ml.param.{
  BooleanParam,
  FloatParam,
  IntParam,
  Param,
  ParamMap,
  ParamValidators
}
import org.apache.spark.ml.util.Identifiable
import org.apache.spark.sql.types.StringType
import org.apache.spark.sql.{Dataset, Row, SparkSession}
import org.slf4j.LoggerFactory

/** Diarizes audio: labels who is speaking, when, and — optionally — what they said.
  *
  * Bundles a speech/overlap segmentation model, a speaker-embedding model, and, when a Whisper
  * ASR sub-model has been bundled at load time and `transcribe` is `true`, a transcript per turn.
  * Input is `AUDIO`, output is `SPEAKER`: one annotation per detected speaker turn, with the
  * speaker label in `result` and `begin`/`end` in milliseconds. When transcription is enabled,
  * the turn's transcript is available at `metadata("transcript")`. Transcripts are in English
  * unless `asrLanguage` names the spoken language: the bundled Whisper model's default prompt
  * asks for English, so other languages come out translated.
  *
  * Transcription is off by default and entirely optional: without a bundled ASR sub-model (see
  * [[ReadSpeakerDiarizerDLModel.loadSavedModel(modelPath:String,spark:*]] `loadSavedModel`'s
  * `asrModelPath`), or with `transcribe` left `false`, `SpeakerDiarizer` only detects who spoke
  * when. Cropping the input audio at each turn's `begin`/`end` and running the existing
  * [[WhisperForCTC]] annotator over the crops is an equally valid alternative that avoids
  * bundling a second model into this annotator's saved package.
  *
  * Pretrained models can be loaded with `pretrained` of the companion object:
  * {{{
  * val diarizer = SpeakerDiarizer.pretrained()
  *   .setInputCols("audio_assembler")
  *   .setOutputCol("speakers")
  * }}}
  *
  * @param uid
  *   required uid for storing annotator to disk
  * @groupname anno Annotator types
  * @groupdesc anno
  *   Required input and expected output annotator types
  * @groupname param Parameters
  * @groupname setParam Parameter setters
  * @groupname getParam Parameter getters
  */
class SpeakerDiarizer(override val uid: String)
    extends AnnotatorModel[SpeakerDiarizer]
    with HasBatchedAnnotateAudio[SpeakerDiarizer]
    with HasAudioFeatureProperties
    with HasMultipleInputAnnotationCols
    with WriteOnnxModel
    with HasEngine {

  override val outputAnnotatorType: AnnotatorType = AnnotatorType.SPEAKER

  /** `channelMode = "stereo"` needs two input columns (one per channel), both `AUDIO` - see
    * [[HasMultipleInputAnnotationCols]].
    */
  override val inputAnnotatorType: AnnotatorType = AnnotatorType.AUDIO

  private val logger = LoggerFactory.getLogger(this.getClass.getName)

  def this() = this(Identifiable.randomUID("SpeakerDiarizer"))

  /** Segmentation model sliding window size, in seconds (Default: `10.0`).
    * @group param
    */
  val windowDuration =
    new FloatParam(
      this,
      "windowDuration",
      "Segmentation model sliding window size, in seconds",
      ParamValidators.gt[Float](0))

  /** @group setParam */
  def setWindowDuration(value: Float): this.type = set(windowDuration, value)

  /** @group getParam */
  def getWindowDuration: Float = $(windowDuration)

  /** Hop between sliding windows, in seconds (Default: `1.0`).
    * @group param
    */
  val stepDuration =
    new FloatParam(
      this,
      "stepDuration",
      "Hop between segmentation sliding windows, in seconds",
      ParamValidators.gt[Float](0))

  /** @group setParam */
  def setStepDuration(value: Float): this.type = set(stepDuration, value)

  /** @group getParam */
  def getStepDuration: Float = $(stepDuration)

  /** Speech-activity onset probability cutoff (Default: `0.5`).
    * @group param
    */
  val onsetThreshold =
    new FloatParam(
      this,
      "onsetThreshold",
      "Speech-activity onset probability cutoff",
      ParamValidators.inRange[Float](0, 1))

  /** @group setParam */
  def setOnsetThreshold(value: Float): this.type = set(onsetThreshold, value)

  /** @group getParam */
  def getOnsetThreshold: Float = $(onsetThreshold)

  /** Speech-activity offset probability cutoff (Default: `0.5`).
    * @group param
    */
  val offsetThreshold =
    new FloatParam(
      this,
      "offsetThreshold",
      "Speech-activity offset probability cutoff",
      ParamValidators.inRange[Float](0, 1))

  /** @group setParam */
  def setOffsetThreshold(value: Float): this.type = set(offsetThreshold, value)

  /** @group getParam */
  def getOffsetThreshold: Float = $(offsetThreshold)

  /** Discard speech turns shorter than this, in seconds (Default: `0.0`).
    * @group param
    */
  val minDurationOn =
    new FloatParam(
      this,
      "minDurationOn",
      "Discard speech turns shorter than this (seconds)",
      ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setMinDurationOn(value: Float): this.type = set(minDurationOn, value)

  /** @group getParam */
  def getMinDurationOn: Float = $(minDurationOn)

  /** Join turns of the same speaker separated by a pause no longer than this, in seconds
    * (Default: `0.5`). The pause is bridged after speakers are assigned, so it never changes who
    * is speaking. A joined turn is never longer than `maxAsrClipSeconds`. `0` keeps a turn for
    * every stretch of speech.
    * @group param
    */
  val minDurationOff = new FloatParam(
    this,
    "minDurationOff",
    "Join turns of the same speaker separated by a pause no longer than this (seconds)",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setMinDurationOff(value: Float): this.type = set(minDurationOff, value)

  /** @group getParam */
  def getMinDurationOff: Float = $(minDurationOff)

  /** Turns shorter than this, in seconds, still get a low-confidence fallback embedding rather
    * than being silently dropped (Default: `0.5`).
    * @group param
    */
  val minSegmentDuration = new FloatParam(
    this,
    "minSegmentDuration",
    "Turns shorter than this (seconds) still get a fallback embedding rather than being dropped",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setMinSegmentDuration(value: Float): this.type = set(minSegmentDuration, value)

  /** @group getParam */
  def getMinSegmentDuration: Float = $(minSegmentDuration)

  /** Exact speaker count, if known. Speakers are joined down to this count however different they
    * sound, after stray noise voiceprints are set aside.
    * @group param
    */
  val numSpeakers = new IntParam(
    this,
    "numSpeakers",
    "Exact speaker count if known",
    ParamValidators.gtEq[Int](1))

  /** @group setParam */
  def setNumSpeakers(value: Int): this.type = set(numSpeakers, value)

  /** @group getParam */
  def getNumSpeakers: Option[Int] = get(numSpeakers)

  /** Lower bound on cluster count when `numSpeakers` is unset (Default: `1`).
    * @group param
    */
  val minSpeakers = new IntParam(
    this,
    "minSpeakers",
    "Lower bound on cluster count",
    ParamValidators.gtEq[Int](1))

  /** @group setParam */
  def setMinSpeakers(value: Int): this.type = set(minSpeakers, value)

  /** @group getParam */
  def getMinSpeakers: Int = $(minSpeakers)

  /** Upper bound on cluster count when `numSpeakers` is unset (Default: `20`).
    * @group param
    */
  val maxSpeakers = new IntParam(
    this,
    "maxSpeakers",
    "Upper bound on cluster count",
    ParamValidators.gtEq[Int](1))

  /** @group setParam */
  def setMaxSpeakers(value: Int): this.type = set(maxSpeakers, value)

  /** @group getParam */
  def getMaxSpeakers: Int = $(maxSpeakers)

  /** Cosine-distance cutoff for agglomerative clustering (Default: `0.4`). It never changes the
    * speaker count when `numSpeakers` is set. A speaker carried over from a prior state is
    * matched up to `0.1` further away.
    * @group param
    */
  val clusteringThreshold =
    new FloatParam(
      this,
      "clusteringThreshold",
      "Cosine-distance cutoff for clustering",
      ParamValidators.inRange[Float](0, 2))

  /** @group setParam */
  def setClusteringThreshold(value: Float): this.type = set(clusteringThreshold, value)

  /** @group getParam */
  def getClusteringThreshold: Float = $(clusteringThreshold)

  /** Whether to add a second turn where two people talk at once (Default: `false`). Output turns
    * then overlap in time. The added turn has the other speaker's label,
    * `metadata("secondarySpeaker") = "true"`, and no transcript or embedding. No effect in stereo
    * mode, where each channel already has its own turns.
    * @group param
    */
  val includeOverlappedSpeakers = new BooleanParam(
    this,
    "includeOverlappedSpeakers",
    "Whether to add a turn for the second speaker where two people talk at once")

  /** @group setParam */
  def setIncludeOverlappedSpeakers(value: Boolean): this.type =
    set(includeOverlappedSpeakers, value)

  /** @group getParam */
  def getIncludeOverlappedSpeakers: Boolean = $(includeOverlappedSpeakers)

  /** Stereo mode only: a channel is silenced while speech on the other one is this many decibels
    * louder (Default: `15`). Without it, the other person leaking into a microphone or phone line
    * is taken for this channel's speaker. Lower it for louder leaks; raise it if someone much
    * quieter than the other side loses words while both talk. `0` turns it off.
    * @group param
    */
  val crosstalkThreshold = new FloatParam(
    this,
    "crosstalkThreshold",
    "Stereo mode: silence a channel while speech on the other is this many dB louder, 0 to turn off",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setCrosstalkThreshold(value: Float): this.type = set(crosstalkThreshold, value)

  /** @group getParam */
  def getCrosstalkThreshold: Float = $(crosstalkThreshold)

  /** Explicit opt-in to populate each output `Annotation`'s `embeddings` field with that turn's
    * raw voice embedding (Default: `false`).
    * @group param
    */
  val persistEmbeddings = new BooleanParam(
    this,
    "persistEmbeddings",
    "Explicit opt-in to populate each Annotation's embeddings field with its voice embedding")

  /** @group setParam */
  def setPersistEmbeddings(value: Boolean): this.type = set(persistEmbeddings, value)

  /** @group getParam */
  def getPersistEmbeddings: Boolean = $(persistEmbeddings)

  /** Whether to run ASR and populate `metadata("transcript")` for each turn (Default: `false`).
    * Needs a Whisper ASR sub-model bundled at load time (see
    * [[ReadSpeakerDiarizerDLModel.loadSavedModel(modelPath:String,spark:*]] `loadSavedModel`'s
    * `asrModelPath`); without one, running the annotator fails with an error.
    * @group param
    */
  val transcribe =
    new BooleanParam(
      this,
      "transcribe",
      "Whether to run ASR and populate metadata(\"transcript\")")

  /** @group setParam */
  def setTranscribe(value: Boolean): this.type = set(transcribe, value)

  /** @group getParam */
  def getTranscribe: Boolean = $(transcribe)

  /** Language of the speech, formatted like Whisper's own tokens (e.g. `<|fr|>`). Unset, the
    * bundled model's default prompt asks for English, so speech in another language comes out
    * translated into English rather than transcribed.
    * @group param
    */
  val asrLanguage = new Param[String](
    this,
    "asrLanguage",
    "Optional target language for transcription, formatted like Whisper's language tokens (e.g. <|en|>)",
    (v: String) => Whisper.isLanguageToken(v))

  /** @group setParam */
  def setAsrLanguage(value: String): this.type = {
    require(
      Whisper.isLanguageToken(value),
      "asrLanguage must be a two or three letter code enclosed like <|en|>")
    set(asrLanguage, value)
  }

  /** @group getParam */
  def getAsrLanguage: Option[String] = get(asrLanguage)

  /** Optional task for the bundled ASR model: `<|transcribe|>` or `<|translate|>`.
    * @group param
    */
  val asrTask = new Param[String](
    this,
    "asrTask",
    "<|transcribe|> or <|translate|>",
    ParamValidators.inArray[String](Array("<|translate|>", "<|transcribe|>")))

  /** @group setParam */
  def setAsrTask(value: String): this.type = {
    require(
      value == "<|translate|>" || value == "<|transcribe|>",
      "asrTask must be either '<|translate|>' or '<|transcribe|>'")
    set(asrTask, value)
  }

  /** @group getParam */
  def getAsrTask: Option[String] = get(asrTask)

  /** Explicit opt-in to populate each output `Annotation`'s `metadata("clusterStateSnapshot")`
    * with a serialized snapshot of the running cluster state, for continuing the same session
    * later through [[priorStateCol]] (Default: `false`). The snapshot contains the average voice
    * embedding of every speaker, even with `persistEmbeddings` off. That is biometric data: store
    * and share it accordingly.
    * @group param
    */
  val persistClusterState = new BooleanParam(
    this,
    "persistClusterState",
    "Explicit opt-in to populate each Annotation's metadata with a cluster-state snapshot, " +
      "which contains every speaker's voice embedding")

  /** @group setParam */
  def setPersistClusterState(value: Boolean): this.type = set(persistClusterState, value)

  /** @group getParam */
  def getPersistClusterState: Boolean = $(persistClusterState)

  /** Name of a string column holding the cluster state each row continues from: the
    * `metadata("clusterStateSnapshot")` of an earlier call over the same session (see
    * [[persistClusterState]]). The same voice then keeps the same speaker label. A null or empty
    * value starts that row from scratch. Unset by default.
    *
    * The state travels with the data, so each row can continue its own session. A chunk with no
    * speech has no turns and so no new snapshot: keep the previous one. `LightPipeline` has no
    * columns and always starts from scratch.
    * @group param
    */
  val priorStateCol = new Param[String](
    this,
    "priorStateCol",
    "String column holding the clusterStateSnapshot each row continues from")

  /** @group setParam */
  def setPriorStateCol(value: String): this.type = set(priorStateCol, value)

  /** @group getParam */
  def getPriorStateCol: Option[String] = get(priorStateCol)

  /** Mean overlap-class probability, over a turn's duration, above which it is flagged
    * `metadata("overlap") = "true"` (Default: `0.3`).
    * @group param
    */
  val overlapThreshold =
    new FloatParam(
      this,
      "overlapThreshold",
      "Mean overlap-class probability that flags a turn",
      ParamValidators.inRange[Float](0, 1))

  /** @group setParam */
  def setOverlapThreshold(value: Float): this.type = set(overlapThreshold, value)

  /** @group getParam */
  def getOverlapThreshold: Float = $(overlapThreshold)

  /** `"mono"` (default: run the full pipeline) or `"stereo"` (two input columns, one speaker per
    * channel: each channel's speech is detected on its own and labelled after the channel,
    * `SPEAKER_00` for the first column and `SPEAKER_01` for the second, with no clustering; a
    * turn is flagged `overlap` when the other channel talks at the same time).
    * @group param
    */
  val channelMode = new Param[String](
    this,
    "channelMode",
    "\"mono\" or \"stereo\"",
    ParamValidators.inArray[String](Array("mono", "stereo")))

  /** @group setParam */
  def setChannelMode(value: String): this.type = {
    require(value == "mono" || value == "stereo", "channelMode must be \"mono\" or \"stereo\"")
    set(channelMode, value)
  }

  /** @group getParam */
  def getChannelMode: String = $(channelMode)

  /** Long audio is analysed in chunks of this size, in seconds. Turns and speakers are worked out
    * over the whole recording, so a chunk boundary never cuts a turn (Default: `300.0`).
    * @group param
    */
  val maxChunkDurationSeconds = new FloatParam(
    this,
    "maxChunkDurationSeconds",
    "Long audio is chunked at this size, in seconds",
    ParamValidators.gt[Float](0))

  /** @group setParam */
  def setMaxChunkDurationSeconds(value: Float): this.type = set(maxChunkDurationSeconds, value)

  /** @group getParam */
  def getMaxChunkDurationSeconds: Float = $(maxChunkDurationSeconds)

  /** Audio context padded onto each side of an internal `maxChunkDurationSeconds` chunk boundary,
    * in seconds (Default: `2.0`).
    * @group param
    */
  val chunkOverlapSeconds = new FloatParam(
    this,
    "chunkOverlapSeconds",
    "Audio context padded onto each side of an internal chunk boundary, in seconds",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setChunkOverlapSeconds(value: Float): this.type = set(chunkOverlapSeconds, value)

  /** @group getParam */
  def getChunkOverlapSeconds: Float = $(chunkOverlapSeconds)

  /** A turn longer than this, in seconds, is cropped (from its start) before being fed to the
    * embedding model (Default: `30.0`).
    * @group param
    */
  val maxEmbeddingClipSeconds = new FloatParam(
    this,
    "maxEmbeddingClipSeconds",
    "A turn longer than this (seconds) is cropped before embedding",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setMaxEmbeddingClipSeconds(value: Float): this.type = set(maxEmbeddingClipSeconds, value)

  /** @group getParam */
  def getMaxEmbeddingClipSeconds: Float = $(maxEmbeddingClipSeconds)

  /** A turn longer than this, in seconds, is transcribed in pieces, split at its quietest spots,
    * and the texts are joined (Default: `30.0`). Whisper reads 30 seconds at a time, so higher
    * values and `0` act like 30 here.
    * @group param
    */
  val maxAsrClipSeconds = new FloatParam(
    this,
    "maxAsrClipSeconds",
    "A turn longer than this (seconds) is transcribed in pieces",
    ParamValidators.gtEq[Float](0))

  /** @group setParam */
  def setMaxAsrClipSeconds(value: Float): this.type = set(maxAsrClipSeconds, value)

  /** @group getParam */
  def getMaxAsrClipSeconds: Float = $(maxAsrClipSeconds)

  setDefault(
    windowDuration -> 10.0f,
    stepDuration -> 1.0f,
    onsetThreshold -> 0.5f,
    offsetThreshold -> 0.5f,
    minDurationOn -> 0.0f,
    minDurationOff -> 0.5f,
    minSegmentDuration -> 0.5f,
    minSpeakers -> 1,
    maxSpeakers -> 20,
    clusteringThreshold -> 0.4f,
    persistEmbeddings -> false,
    includeOverlappedSpeakers -> false,
    crosstalkThreshold -> 15.0f,
    transcribe -> false,
    persistClusterState -> false,
    overlapThreshold -> 0.3f,
    channelMode -> "mono",
    maxChunkDurationSeconds -> 300.0f,
    chunkOverlapSeconds -> 2.0f,
    maxEmbeddingClipSeconds -> 30.0f,
    maxAsrClipSeconds -> 30.0f,
    batchSize -> 1)

  /** Sets the expected number of speakers for a common kind of recording. It changes only the
    * defaults of `minSpeakers` and `maxSpeakers`, so a value you set yourself always wins, before
    * or after this call. Channel mode and transcription are never touched.
    *
    * @param profile
    *   `"call_center"` (1 to 2 speakers), `"meeting"` (2 to 12) or `"podcast"` (1 to 6)
    * @group setParam
    */
  def useProfile(profile: String): this.type = {
    val (min, max) = profile match {
      case "call_center" => (1, 2)
      case "meeting" => (2, 12)
      case "podcast" => (1, 6)
      case other =>
        throw new IllegalArgumentException(
          s"Unknown profile '$other'. Expected one of: call_center, meeting, podcast")
    }
    setDefault(minSpeakers -> min, maxSpeakers -> max)
  }

  /** The non-ONNX-weight configuration a bundled Whisper ASR sub-model needs to reconstruct a
    * working `Whisper` instance on read. Unset (and never written) unless `loadSavedModel` was
    * given an `asrModelPath`; the inherited Features machinery persists/restores these the same
    * way `WhisperForCTC` persists its own copies of the same four fields.
    */
  private[audio] val asrPreprocessor: StructFeature[WhisperPreprocessor] =
    new StructFeature(this, "asrPreprocessor").setProtected()

  private[audio] def setAsrPreprocessor(value: WhisperPreprocessor): this.type =
    set(asrPreprocessor, value)

  private[audio] val asrVocabulary: MapFeature[String, Int] =
    new MapFeature(this, "asrVocabulary").setProtected()

  private[audio] def setAsrVocabulary(value: Map[String, Int]): this.type =
    set(asrVocabulary, value)

  private[audio] val asrAddedSpecialTokens: MapFeature[String, Int] =
    new MapFeature(this, "asrAddedSpecialTokens").setProtected()

  private[audio] def setAsrAddedSpecialTokens(value: Map[String, Int]): this.type =
    set(asrAddedSpecialTokens, value)

  private[audio] val asrGenerationConfig: StructFeature[GenerationConfig] =
    new StructFeature(this, "asrGenerationConfig").setProtected()

  private[audio] def setAsrGenerationConfig(value: GenerationConfig): this.type =
    set(asrGenerationConfig, value)

  private[audio] var _model: Option[Broadcast[SpeakerDiarization]] = None

  /** @group getParam */
  def getModelIfNotSet: SpeakerDiarization = _model.get.value

  /** @group setParam */
  def setModelIfNotSet(
      spark: SparkSession,
      segmentation: OnnxWrapper,
      embedding: OnnxWrapper,
      whisper: Option[Whisper] = None): this.type = {
    if (_model.isEmpty) {
      _model = Some(
        spark.sparkContext.broadcast(
          new SpeakerDiarization(segmentation, embedding, whisper, ModelSamplingRate)))
    }
    this
  }

  /** `defaultCopy` (the inherited implementation) builds the copy via reflection, calling only
    * the `uid`-arg constructor, so `_model` (set later, via `setModelIfNotSet`/`load`, never by
    * the constructor) is left `None` on the copy. Left unfixed, any `.copy()` of a loaded
    * annotator throws `NoSuchElementException` the moment it has to run inference. The broadcast
    * itself is safe to share unchanged between the original and the copy.
    */
  override def copy(extra: ParamMap): SpeakerDiarizer = {
    val copied = super.copy(extra)
    copied._model = this._model
    // `features` (asrPreprocessor/asrVocabulary/... and any added later) live in a per-instance
    // ArrayBuffer, not in Spark's paramMap, so the reflection-based super.copy() above leaves
    // them unset on the fresh instance. Both instances are the same class built through the same
    // constructor, so their `features` line up 1:1 in declaration order.
    this.features.zip(copied.features).foreach { case (original, target) =>
      target.setValue(original.get)
    }
    copied
  }

  override def onWrite(path: String, spark: SparkSession): Unit = {
    super.onWrite(path, spark)
    val model = getModelIfNotSet
    writeOnnxModels(
      path,
      spark,
      Seq(
        (model.segmentationWrapper, "segmentation_model"),
        (model.embeddingWrapper, "embedding_model")),
      SpeakerDiarizer.suffix)

    model.whisper.foreach { whisperModel =>
      val wrappers = whisperModel.onnxWrappers.getOrElse(
        throw new IllegalStateException(
          "SpeakerDiarizer's bundled ASR sub-model must be ONNX-backed"))
      writeOnnxModels(
        path,
        spark,
        Seq(
          (wrappers.encoder, "asr_encoder_model"),
          (wrappers.decoder, "asr_decoder_model"),
          (wrappers.decoderWithPast, "asr_decoder_with_past_model")),
        SpeakerDiarizer.suffix)
    }
  }

  /** The rate the segmentation, embedding and Whisper models were trained on. */
  private val ModelSamplingRate = 16000

  /** Metadata key that carries a row's `priorStateCol` value into `batchAnnotate`. */
  private val PriorStateKey = "speakerDiarizerPriorState"

  /** Rejects settings that cannot work together, instead of running and returning less. */
  private def validateSettings(): Unit = {
    require(
      getStepDuration <= getWindowDuration,
      s"stepDuration ($getStepDuration) must not exceed windowDuration ($getWindowDuration), " +
        "or the audio between windows is never looked at")
    require(
      getMinSpeakers <= getMaxSpeakers,
      s"minSpeakers ($getMinSpeakers) must not exceed maxSpeakers ($getMaxSpeakers)")
    require(getSamplingRate > 0, s"samplingRate ($getSamplingRate) must be positive")
    require(
      !getTranscribe || _model.forall(_.value.whisper.isDefined),
      "transcribe is true, but this model has no Whisper sub-model. Load it with " +
        "loadSavedModel(modelPath, spark, asrModelPath), or setTranscribe(false).")
  }

  override protected def beforeAnnotate(dataset: Dataset[_]): Dataset[_] = {
    validateSettings()
    getPriorStateCol.foreach { column =>
      require(
        dataset.schema.fields.exists(f => f.name == column && f.dataType == StringType),
        s"priorStateCol '$column' must be a string column of the input DataFrame")
    }
    dataset
  }

  override protected def toAudioAnnotations(row: Row): Array[AnnotationAudio] = {
    val annotations = super.toAudioAnnotations(row)
    getPriorStateCol
      .flatMap(column => Option(row.getAs[String](column)))
      .filter(_.nonEmpty) match {
      case Some(state) =>
        annotations.map(a => a.copy(metadata = a.metadata + (PriorStateKey -> state)))
      case None => annotations
    }
  }

  /** Brings one channel to the models' sampling rate. Floats carry no rate, so `samplingRate` is
    * trusted; integer PCM passed without scaling is the one mistake the values give away.
    */
  private def prepare(audio: AnnotationAudio): AnnotationAudio = {
    val tooLarge =
      audio.result.exists(v => !v.isNaN && !v.isInfinite && math.abs(v) > 10.0f)
    require(
      !tooLarge,
      "Audio samples must be floats scaled to about -1.0 to 1.0. These are far larger, which " +
        "usually means 16-bit integer samples: divide them by 32768.")
    val samples =
      if (getSamplingRate == ModelSamplingRate) audio.result
      else {
        // A NaN or Infinity would spread through the resampling filter.
        val finite = audio.result.map(v => if (v.isNaN || v.isInfinite) 0.0f else v)
        AudioResampler.resample(finite, getSamplingRate, ModelSamplingRate)
      }
    audio.copy(result = samples, metadata = audio.metadata - PriorStateKey)
  }

  override def batchAnnotate(
      batchedAnnotations: Seq[Array[AnnotationAudio]]): Seq[Seq[Annotation]] = {
    validateSettings()

    val options = DiarizationOptions(
      windowDurationSeconds = getWindowDuration,
      stepDurationSeconds = getStepDuration,
      onsetThreshold = getOnsetThreshold,
      offsetThreshold = getOffsetThreshold,
      minDurationOnSeconds = getMinDurationOn,
      minDurationOffSeconds = getMinDurationOff,
      minSegmentDurationSeconds = getMinSegmentDuration,
      numSpeakers = getNumSpeakers,
      minSpeakers = getMinSpeakers,
      maxSpeakers = getMaxSpeakers,
      clusteringThreshold = getClusteringThreshold,
      maxChunkDurationSeconds = getMaxChunkDurationSeconds,
      channelMode = getChannelMode,
      transcribe = getTranscribe,
      asrTask = getAsrTask,
      asrLanguage = getAsrLanguage,
      overlapDetectionThreshold = getOverlapThreshold,
      chunkOverlapSeconds = getChunkOverlapSeconds,
      persistEmbeddings = getPersistEmbeddings,
      maxEmbeddingClipSeconds = getMaxEmbeddingClipSeconds,
      maxAsrClipSeconds = getMaxAsrClipSeconds,
      includeOverlappedSpeakers = getIncludeOverlappedSpeakers,
      crosstalkThresholdDb = getCrosstalkThreshold)

    // Each row is diarized on its own, from its own prior state if it has one: a batch of
    // unrelated recordings must not leak speakers between files. Rows run one after another
    // because each ONNX session already uses its own intra-op threads.
    batchedAnnotations.map { audioAnnotations =>
      if (audioAnnotations.nonEmpty) {
        val priorState = audioAnnotations
          .flatMap(_.metadata.get(PriorStateKey))
          .headOption
          .map(SpeakerClustering.deserializeState)
        val rowOptions = options.copy(
          priorState = priorState.getOrElse(ClusterState.empty),
          forceExactSpeakerCount = priorState.isEmpty)
        val (annotationsPerInput, newState) =
          getModelIfNotSet.diarize(audioAnnotations.toSeq.map(prepare), rowOptions)
        val flattened = annotationsPerInput.flatten
        if (getPersistClusterState) {
          val snapshot = SpeakerClustering.serializeState(newState)
          flattened.map(annotation =>
            annotation.copy(metadata =
              annotation.metadata + ("clusterStateSnapshot" -> snapshot)))
        } else flattened
      } else Seq.empty
    }
  }
}

trait ReadablePretrainedSpeakerDiarizerModel
    extends ParamsAndFeaturesReadable[SpeakerDiarizer]
    with HasPretrained[SpeakerDiarizer] {
  override val defaultModelName: Some[String] = Some("speaker_diarizer_wespeaker")
  override val defaultLang: String = "xx"

  /** Java compliant-overrides */
  override def pretrained(): SpeakerDiarizer = super.pretrained()

  override def pretrained(name: String): SpeakerDiarizer = super.pretrained(name)

  override def pretrained(name: String, lang: String): SpeakerDiarizer =
    super.pretrained(name, lang)

  override def pretrained(name: String, lang: String, remoteLoc: String): SpeakerDiarizer =
    super.pretrained(name, lang, remoteLoc)
}

trait ReadSpeakerDiarizerDLModel extends ReadOnnxModel {
  this: ParamsAndFeaturesReadable[SpeakerDiarizer] =>

  override val onnxFile: String = "speaker_diarizer_onnx"
  val suffix: String = "_speaker_diarizer"

  /** Models already read in this JVM, by saved folder. ONNX Runtime sessions are never closed, so
    * a fresh set per `load()` of the same folder piles up until the GPU runs out of memory.
    * Reusing the broadcast reuses its sessions. The key includes every file's size and
    * modification time, so a folder overwritten with a new model is read again.
    */
  // ponytail: entries are never evicted; memory grows with the number of distinct saved
  // models loaded per JVM. Add eviction plus session close() if that ever gets large.
  private val loadedModels =
    scala.collection.mutable.Map.empty[String, (SparkContext, Broadcast[SpeakerDiarization])]

  private def savedModelKey(path: String, spark: SparkSession): String = {
    val fs =
      FileSystem.get(
        ResourceHelper.hadoopUriFromPath(path),
        spark.sparkContext.hadoopConfiguration)
    val root = fs.makeQualified(new Path(path))
    val files = fs.listFiles(root, true)
    val stamps = Iterator
      .continually(files)
      .takeWhile(_.hasNext)
      .map(_.next())
      .map(f => s"${f.getPath}:${f.getLen}:${f.getModificationTime}")
      .toSeq
      .sorted
    (root.toString +: stamps).mkString("|")
  }

  def readModel(instance: SpeakerDiarizer, path: String, spark: SparkSession): Unit =
    loadedModels.synchronized {
      val key = savedModelKey(path, spark)
      loadedModels.get(key) match {
        case Some((sc, model)) if (sc eq spark.sparkContext) && !sc.isStopped =>
          instance._model = Some(model)
        case _ =>
          readModelFromDisk(instance, path, spark)
          loadedModels(key) = (spark.sparkContext, instance._model.get)
      }
    }

  private def readModelFromDisk(
      instance: SpeakerDiarizer,
      path: String,
      spark: SparkSession): Unit = {
    instance.getEngine match {
      case ONNX.name =>
        val coreWrappers =
          readOnnxModels(path, spark, Seq("segmentation_model", "embedding_model"), suffix)

        // Gated on the ASR Features actually being present, not on the current `transcribe`
        // value: `transcribe` is a pure runtime toggle a caller may still flip on after loading
        // (see loadSavedModel's docs), so gating the sub-model's existence on it would silently
        // and permanently drop a bundled-but-not-yet-enabled ASR sub-model on every reload.
        // Checking all four Features together (not just one) also means a partially-written
        // bundle degrades to "no ASR" here instead of crashing later on a missing Feature.
        val asrBundlePresent =
          instance.asrPreprocessor.get.isDefined &&
            instance.asrVocabulary.get.isDefined &&
            instance.asrAddedSpecialTokens.get.isDefined &&
            instance.asrGenerationConfig.get.isDefined

        val whisperModel: Option[Whisper] =
          if (asrBundlePresent) {
            val asrWrappers = readOnnxModels(
              path,
              spark,
              Seq("asr_encoder_model", "asr_decoder_model", "asr_decoder_with_past_model"),
              suffix,
              dataFilePostfix = ".onnx_data")
            val encoderDecoderWrappers = EncoderDecoderWrappers(
              asrWrappers("asr_encoder_model"),
              decoder = asrWrappers("asr_decoder_model"),
              decoderWithPast = asrWrappers("asr_decoder_with_past_model"))
            Some(
              new Whisper(
                None,
                Some(encoderDecoderWrappers),
                None,
                preprocessor = instance.asrPreprocessor.getOrDefault,
                vocabulary = instance.asrVocabulary.getOrDefault,
                addedSpecialTokens = instance.asrAddedSpecialTokens.getOrDefault,
                generationConfig = instance.asrGenerationConfig.getOrDefault))
          } else None

        instance.setModelIfNotSet(
          spark,
          coreWrappers("segmentation_model"),
          coreWrappers("embedding_model"),
          whisperModel)
      case _ =>
        throw new Exception(notSupportedEngineError)
    }
  }

  addReader(readModel)

  /** Loads segmentation + embedding ONNX weights from `modelPath`. */
  def loadSavedModel(modelPath: String, spark: SparkSession): SpeakerDiarizer =
    loadSavedModel(modelPath, spark, asrModelPath = None)

  /** Java/Py4J-friendly overload of the `Option[String]` variant below. */
  def loadSavedModel(
      modelPath: String,
      spark: SparkSession,
      asrModelPath: String): SpeakerDiarizer =
    loadSavedModel(modelPath, spark, Option(asrModelPath))

  /** Loads segmentation + embedding ONNX weights from `modelPath`, optionally bundling ASR fusion
    * by pointing `asrModelPath` at a separate directory holding a standard `optimum-cli export
    * onnx`-shaped Whisper export. Bundling an ASR sub-model does not itself enable transcription:
    * call `.setTranscribe(true)` on the returned annotator too.
    */
  def loadSavedModel(
      modelPath: String,
      spark: SparkSession,
      asrModelPath: Option[String]): SpeakerDiarizer = {
    // Py4J can pass a literal null here instead of None: overload resolution picks this
    // Option[String] overload for loadSavedModel(..., asr_model_path=None) but doesn't wrap it.
    // Option(...).flatten normalizes null/None/Some alike.
    val safeAsrModelPath = Option(asrModelPath).flatten

    // Only ONNX can be saved and loaded with the diarizer. Say so now, not after a long run.
    val localAsrModel = safeAsrModelPath.map { path =>
      val (localPath, engine) = modelSanityCheck(path, isEncoderDecoder = true, withPast = true)
      require(
        engine == ONNX.name,
        s"asrModelPath must hold an ONNX export of Whisper, but $path holds a $engine model.")
      localPath
    }

    val annotatorModel = new SpeakerDiarizer()
    annotatorModel.set(annotatorModel.engine, ONNX.name)

    val segmentationWrapper = OnnxWrapper.read(
      spark,
      modelPath,
      zipped = false,
      useBundle = true,
      modelName = "segmentation_model",
      onnxFileSuffix = None)
    val embeddingWrapper = OnnxWrapper.read(
      spark,
      modelPath,
      zipped = false,
      useBundle = true,
      modelName = "embedding_model",
      onnxFileSuffix = None)

    val whisperModel = localAsrModel.map { path =>
      WhisperForCTC.loadSavedModel(path, spark).getModelIfNotSet
    }
    whisperModel.foreach { w =>
      annotatorModel
        .setAsrPreprocessor(w.preprocessor)
        .setAsrVocabulary(w.vocabulary)
        .setAsrAddedSpecialTokens(w.addedSpecialTokens)
        .setAsrGenerationConfig(w.generationConfig)
    }

    annotatorModel.setModelIfNotSet(spark, segmentationWrapper, embeddingWrapper, whisperModel)
    annotatorModel
  }
}

/** This is the companion object of [[SpeakerDiarizer]]. Please refer to that class for the
  * documentation.
  */
object SpeakerDiarizer
    extends ReadablePretrainedSpeakerDiarizerModel
    with ReadSpeakerDiarizerDLModel
