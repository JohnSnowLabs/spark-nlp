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
import com.johnsnowlabs.ml.ai.util.Diarization.{ClusterState, SpeakerClustering}
import com.johnsnowlabs.ml.ai.util.Generation.GenerationConfig
import com.johnsnowlabs.ml.onnx.OnnxWrapper.EncoderDecoderWrappers
import com.johnsnowlabs.ml.onnx.{OnnxWrapper, ReadOnnxModel, WriteOnnxModel}
import com.johnsnowlabs.ml.util.LoadExternalModel.notSupportedEngineError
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
import org.apache.spark.sql.SparkSession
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
    with HasEngine
    with HasGeneratorProperties {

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

  /** Merge speech runs separated by a gap shorter than this, in seconds (Default: `0.0`).
    * @group param
    */
  val minDurationOff = new FloatParam(
    this,
    "minDurationOff",
    "Merge speech runs separated by a gap shorter than this (seconds)",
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

  /** Exact speaker count, if known: skips threshold search entirely.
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

  /** Cosine-distance cutoff for agglomerative clustering, ignored if `numSpeakers` is set
    * (Default: `0.5`).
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
    * Only has an effect when a Whisper ASR sub-model was bundled at load time (see
    * [[ReadSpeakerDiarizerDLModel.loadSavedModel(modelPath:String,spark:*]] `loadSavedModel`'s
    * `asrModelPath`); otherwise this is a no-op.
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
    (v: String) => v.length == 6 && v.startsWith("<|") && v.endsWith("|>"))

  /** @group setParam */
  def setAsrLanguage(value: String): this.type = {
    require(
      value.length == 6 && value.startsWith("<|") && value.endsWith("|>"),
      "asrLanguage must be a two-letter code enclosed like <|en|>")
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
    * later via [[setStreamingPriorState]] (Default: `false`).
    * @group param
    */
  val persistClusterState = new BooleanParam(
    this,
    "persistClusterState",
    "Explicit opt-in to populate each Annotation's metadata with a cluster-state snapshot")

  /** @group setParam */
  def setPersistClusterState(value: Boolean): this.type = set(persistClusterState, value)

  /** @group getParam */
  def getPersistClusterState: Boolean = $(persistClusterState)

  /** Explicitly threads a serialized cluster-state blob (from a prior call's
    * `metadata("clusterStateSnapshot")`, see [[persistClusterState]]) into the next `transform()`
    * call on this instance, so the same voice keeps the same speaker label across the two calls.
    *
    * This state is held on the driver-side annotator instance, not a Param. Because Spark
    * serializes a fresh copy of this instance to each executor per `transform()` action, it
    * cannot be auto-cleared once "consumed": call [[unsetStreamingPriorState]] yourself once the
    * `transform()` whose result you intend this state for has actually been materialized (e.g.
    * after `.collect()`), or reuse of this instance for a later, unrelated `transform()` will
    * silently resume from this same prior state again. Each row in a batch is always diarized
    * independently: this state is applied identically to every row, not accumulated across rows,
    * so it is only meaningful when the DataFrame being transformed holds rows from the one
    * session/recording this state belongs to.
    * @group setParam
    */
  def setStreamingPriorState(blob: String): this.type = {
    this.synchronized {
      _explicitPriorState = Some(SpeakerClustering.deserializeState(blob))
    }
    this
  }

  /** Clears any prior state set via [[setStreamingPriorState]]. Call this once you have
    * materialized the `transform()` call that state was intended for.
    * @group setParam
    */
  def unsetStreamingPriorState(): this.type = {
    this.synchronized {
      _explicitPriorState = None
    }
    this
  }

  /** Reads the explicit prior state without clearing it: as documented on
    * [[setStreamingPriorState]], it applies to every batch until [[unsetStreamingPriorState]].
    * Clearing it here would drop it for every batch after the first in a partition. Synchronizes
    * on `this` rather than a dedicated lock object, since a plain `Object` field would break
    * Spark's closure-cleaner serialization check (`java.lang.Object` isn't `Serializable`).
    */
  private def explicitPriorState: Option[ClusterState] =
    this.synchronized(_explicitPriorState)

  private var _explicitPriorState: Option[ClusterState] = None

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
  val channelMode = new Param[String](this, "channelMode", "\"mono\" or \"stereo\"")

  /** @group setParam */
  def setChannelMode(value: String): this.type = {
    require(value == "mono" || value == "stereo", "channelMode must be \"mono\" or \"stereo\"")
    set(channelMode, value)
  }

  /** @group getParam */
  def getChannelMode: String = $(channelMode)

  /** Long audio is processed in chunks of this size, in seconds, with cluster centroids carried
    * across chunks (Default: `300.0`).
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

  /** A turn longer than this, in seconds, is cropped (from its start) before being transcribed
    * (Default: `30.0`).
    * @group param
    */
  val maxAsrClipSeconds = new FloatParam(
    this,
    "maxAsrClipSeconds",
    "A turn longer than this (seconds) is cropped before transcription",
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
    minDurationOff -> 0.0f,
    minSegmentDuration -> 0.5f,
    minSpeakers -> 1,
    maxSpeakers -> 20,
    clusteringThreshold -> 0.5f,
    persistEmbeddings -> false,
    transcribe -> false,
    persistClusterState -> false,
    overlapThreshold -> 0.3f,
    channelMode -> "mono",
    maxChunkDurationSeconds -> 300.0f,
    chunkOverlapSeconds -> 2.0f,
    maxEmbeddingClipSeconds -> 30.0f,
    maxAsrClipSeconds -> 30.0f,
    batchSize -> 1,
    minOutputLength -> 0,
    maxOutputLength -> 448,
    doSample -> false,
    temperature -> 1.0,
    topK -> 1,
    topP -> 1.0,
    repetitionPenalty -> 1.0,
    noRepeatNgramSize -> 0,
    beamSize -> 1,
    nReturnSequences -> 1)

  /** Applies a bundle of sensible defaults for a common recording shape, then returns `this` so
    * individual `set*` calls after it can still override any of them.
    *
    * @param profile
    *   one of `"call_center"` (2-party, stereo-first), `"meeting"` (several participants, mono),
    *   or `"podcast"` (few hosts, mono, favors precision over recall on speaker count)
    * @group setParam
    */
  def useProfile(profile: String): this.type = {
    profile match {
      case "call_center" =>
        setChannelMode("stereo").setTranscribe(true).setMinSpeakers(1).setMaxSpeakers(2)
      case "meeting" =>
        setChannelMode("mono")
          .setTranscribe(true)
          .setMinSpeakers(2)
          .setMaxSpeakers(12)
      case "podcast" =>
        setChannelMode("mono")
          .setTranscribe(true)
          .setMinSpeakers(1)
          .setMaxSpeakers(6)
      case other =>
        throw new IllegalArgumentException(
          s"Unknown profile '$other'. Expected one of: call_center, meeting, podcast")
    }
    this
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
          new SpeakerDiarization(segmentation, embedding, whisper, getSamplingRate)))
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

  override def batchAnnotate(
      batchedAnnotations: Seq[Array[AnnotationAudio]]): Seq[Seq[Annotation]] = {
    require(
      getStepDuration <= getWindowDuration,
      s"stepDuration ($getStepDuration) must not exceed windowDuration ($getWindowDuration), " +
        "or the audio between windows is never looked at")
    require(
      getMinSpeakers <= getMaxSpeakers,
      s"minSpeakers ($getMinSpeakers) must not exceed maxSpeakers ($getMaxSpeakers)")

    val priorState = explicitPriorState
    val hadExplicitPriorState = priorState.isDefined
    val initialPriorState = priorState.getOrElse(ClusterState.empty)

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
      asrMaxOutputLength = getMaxOutputLength,
      asrMinOutputLength = getMinOutputLength,
      asrDoSample = getDoSample,
      asrBeamSize = getBeamSize,
      asrNumReturnSequences = getNReturnSequences,
      asrTemperature = getTemperature,
      asrTopK = getTopK,
      asrTopP = getTopP,
      asrRepetitionPenalty = getRepetitionPenalty,
      asrNoRepeatNgramSize = getNoRepeatNgramSize,
      asrRandomSeed = getRandomSeed,
      asrTask = getAsrTask,
      asrLanguage = getAsrLanguage,
      priorState = initialPriorState,
      overlapDetectionThreshold = getOverlapThreshold,
      chunkOverlapSeconds = getChunkOverlapSeconds,
      persistEmbeddings = getPersistEmbeddings,
      forceExactSpeakerCount = !hadExplicitPriorState,
      maxEmbeddingClipSeconds = getMaxEmbeddingClipSeconds,
      maxAsrClipSeconds = getMaxAsrClipSeconds)

    // Every row diarizes independently from the same initialPriorState - never threaded row to
    // row, since a batch of unrelated recordings must not leak speakers between files. Carrying
    // state across recordings is only the explicit setStreamingPriorState/persistClusterState
    // round trip above.
    //
    // Rows are safe to run concurrently, but not necessarily faster: batchSize defaults to 1 (so
    // `.par` would just pay ForkJoinPool overhead for a single element), and each row's ONNX
    // session already parallelizes internally via its own intra-op thread pool, which would
    // oversubscribe cores if nested under `.par` for batchSize > 1. Plain, sequential .map.
    batchedAnnotations.map { audioAnnotations =>
      if (audioAnnotations.nonEmpty) {
        val (annotationsPerInput, newState) =
          getModelIfNotSet.diarize(audioAnnotations.toSeq, options)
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

    val whisperModel = safeAsrModelPath.map { path =>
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
