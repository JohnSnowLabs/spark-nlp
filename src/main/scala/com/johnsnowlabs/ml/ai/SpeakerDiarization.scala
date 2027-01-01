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

package com.johnsnowlabs.ml.ai

import ai.onnxruntime.OnnxTensor
import com.johnsnowlabs.ml.ai.util.Diarization._
import com.johnsnowlabs.ml.onnx.OnnxSession
import com.johnsnowlabs.ml.onnx.OnnxWrapper
import com.johnsnowlabs.ml.util.LinAlg
import com.johnsnowlabs.nlp.annotators.audio.feature_extractor.KaldiFbank
import com.johnsnowlabs.nlp.{Annotation, AnnotationAudio, AnnotatorType}
import org.slf4j.LoggerFactory

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer
import scala.util.{Failure, Success, Try}

/** Options controlling one `SpeakerDiarization.diarize` call. */
case class DiarizationOptions(
    windowDurationSeconds: Float = 10.0f,
    stepDurationSeconds: Float = 1.0f,
    onsetThreshold: Float = 0.5f,
    offsetThreshold: Float = 0.5f,
    minDurationOnSeconds: Float = 0.0f,
    minDurationOffSeconds: Float = 0.5f,
    minSegmentDurationSeconds: Float = 0.5f,
    numSpeakers: Option[Int] = None,
    minSpeakers: Int = 1,
    maxSpeakers: Int = 20,
    clusteringThreshold: Double = 0.4,
    maxChunkDurationSeconds: Float = 300.0f,
    channelMode: String = "mono",
    transcribe: Boolean = false,
    asrTask: Option[String] = None,
    asrLanguage: Option[String] = None,
    priorState: ClusterState = ClusterState.empty,
    overlapDetectionThreshold: Double = 0.3,
    chunkOverlapSeconds: Float = 2.0f,
    persistEmbeddings: Boolean = false,
    forceExactSpeakerCount: Boolean = true,
    maxEmbeddingClipSeconds: Float = 30.0f,
    maxAsrClipSeconds: Float = 30.0f,
    includeOverlappedSpeakers: Boolean = false,
    crosstalkThresholdDb: Float = 15.0f)

/** Orchestrates the segmentation, embedding, and (optional) Whisper ASR sub-models behind
  * `SpeakerDiarizer`, plus the clustering, overlap surfacing, and output assembly around them.
  */
private[johnsnowlabs] class SpeakerDiarization(
    val segmentationWrapper: OnnxWrapper,
    val embeddingWrapper: OnnxWrapper,
    val whisper: Option[Whisper],
    samplingRate: Int)
    extends Serializable {

  private val logger = LoggerFactory.getLogger(this.getClass.getName)
  private val onnxSessionOptions: Map[String, String] = new OnnxSession().getSessionOptions

  private def validateMillis(ms: Long): Int = {
    if (ms > Int.MaxValue || ms < 0) {
      throw new IllegalArgumentException(
        s"Timestamp ${ms}ms exceeds the maximum SpeakerDiarizer can represent " +
          "(Int.MaxValue milliseconds, ~24.8 days), since Annotation.begin/end are Int-typed " +
          "milliseconds. Split this recording into shorter inputs before diarizing.")
    }
    ms.toInt
  }

  private def toMillis(sampleIndex: Long): Int =
    validateMillis(math.round(sampleIndex.toDouble / samplingRate * 1000))

  private def cropToMaxSeconds(clip: Array[Float], maxSeconds: Float): Array[Float] = {
    val maxSamples = (maxSeconds * samplingRate).toInt
    if (maxSamples > 0 && clip.length > maxSamples) {
      logger.warn(
        f"Cropping a ${clip.length.toDouble / samplingRate}%.1fs turn down to " +
          f"$maxSeconds%.1fs before running inference on it.")
      clip.take(maxSamples)
    } else clip
  }

  /** Runs the full pipeline over one batch of audio rows. */
  def diarize(
      batchAudio: Seq[AnnotationAudio],
      options: DiarizationOptions): (Seq[Seq[Annotation]], ClusterState) = {

    if (options.channelMode == "stereo") return diarizeStereo(batchAudio, options)

    require(
      batchAudio.length == 1,
      s"channelMode=mono requires exactly 1 input column, got ${batchAudio.length}. " +
        "Set channelMode to \"stereo\" for 2 input columns (one per channel), or use " +
        "useProfile to configure channelMode consistently with the number of input columns.")

    var runningState = options.priorState
    val perRowAnnotations = batchAudio.map { annotationAudio =>
      if (annotationAudio.result.isEmpty) Seq.empty[Annotation]
      else {
        val (annotations, newState) =
          diarizeSingleClip(annotationAudio, options, runningState)
        runningState = newState
        annotations
      }
    }
    (perRowAnnotations, runningState)
  }

  /** `channelMode = "stereo"`: one speaker per input channel. Each channel goes through the
    * normal speech detection (and, if enabled, per-turn transcription) as a one-speaker
    * recording, and its turns are labelled after the channel: SPEAKER_00 for the first input
    * column, SPEAKER_01 for the second. No clustering across channels. A turn is flagged
    * `overlap` when the other channel is speaking at the same time.
    */
  private def diarizeStereo(
      batchAudio: Seq[AnnotationAudio],
      options: DiarizationOptions): (Seq[Seq[Annotation]], ClusterState) = {
    require(
      batchAudio.length == 2,
      s"channelMode=stereo requires exactly 2 input column(s), got ${batchAudio.length}. " +
        "Set two input columns (one per channel) with setInputCols, or use useProfile to " +
        "configure channelMode consistently with the number of input columns.")
    val oneSpeaker = options.copy(
      numSpeakers = Some(1),
      forceExactSpeakerCount = true,
      priorState = ClusterState.empty,
      includeOverlappedSpeakers = false)
    val clean = batchAudio.map(a => a.copy(result = finiteSamples(a.result)))
    val gated =
      if (options.crosstalkThresholdDb <= 0) clean
      else {
        // Loud is not enough to gate on: hold music or line noise would erase a quiet voice.
        // Only the spans matter here, so the voiceprint model is stubbed out.
        val speech = clean.map(a =>
          segmentAndEmbed(
            a.result,
            oneSpeaker.copy(minDurationOnSeconds = 0f),
            noVoiceprint).turns
            .map(t => (t.beginMs, t.endMs)))
        clean.indices.map { c =>
          clean(c).copy(result = SpeakerDiarization.muteCrosstalk(
            clean(c).result,
            clean(1 - c).result,
            samplingRate,
            options.crosstalkThresholdDb,
            speech(1 - c)))
        }
      }
    // The channel says who is speaking, so voiceprints are only worth their time (and the risk of
    // losing a turn to a failure) when the caller asked to have them.
    val embed: Array[Float] => Array[Float] =
      if (options.persistEmbeddings) runEmbeddingModel else noVoiceprint
    val perChannel = gated.zipWithIndex.map { case (audio, channelIdx) =>
      val turns =
        if (audio.result.isEmpty) Seq.empty[Annotation]
        else diarizeSingleClip(audio, oneSpeaker, ClusterState.empty, embed)._1
      turns.map { a =>
        val label = if (a.result == "UNKNOWN") a.result else f"SPEAKER_$channelIdx%02d"
        a.copy(
          result = label,
          metadata = a.metadata - "overlapClasses" + ("channel" -> channelIdx.toString) +
            ("confidence" -> (if (label == "UNKNOWN") "0.0000" else "1.0000")))
      }
    }
    // Turn edges land up to 0.3s apart even when nobody talks over anyone, so a shorter shared
    // stretch is not overlap.
    def crossTalk(a: Annotation, others: Seq[Annotation]): Boolean =
      others
        .filter(_.result != "UNKNOWN")
        .map(o => math.max(0, math.min(a.end, o.end) - math.max(a.begin, o.begin)))
        .sum >= 400
    val row = perChannel.zipWithIndex
      .flatMap { case (turns, idx) =>
        val others = perChannel(1 - idx)
        turns.map(a =>
          a.copy(metadata = a.metadata + ("overlap" -> crossTalk(a, others).toString)))
      }
      .sortBy(a => (a.begin, a.end))
    (Seq(row), ClusterState.empty)
  }

  /** @param failedRanges
    *   begin, end (ms) and error of audio a model failed on, so no turn could be made from it
    */
  private case class CollectedTurns(
      turns: Seq[SpeakerTurn],
      overlapById: Map[String, Boolean],
      overlapClassById: Map[String, String],
      shortSegmentById: Map[String, Boolean],
      failedRanges: Seq[(Int, Int, String)],
      segmentationFailureCount: Int,
      // Start sample and per-frame speaker slots of each window, for includeOverlappedSpeakers.
      windows: Seq[(Int, Array[Int])] = Seq.empty)

  /** A single NaN or Infinity spreads through every model window it lands in: 200 NaN samples in
    * a minute of speech used to turn the whole minute into one unusable turn.
    */
  private def finiteSamples(samples: Array[Float]): Array[Float] = {
    val badSamples = samples.count(v => v.isNaN || v.isInfinite)
    if (badSamples == 0) samples
    else {
      logger.warn(s"Replacing $badSamples NaN/Infinity audio sample(s) with silence")
      samples.map(v => if (v.isNaN || v.isInfinite) 0f else v)
    }
  }

  /** Stands in for the voiceprint model where nobody looks at the voiceprints. */
  private def noVoiceprint(clip: Array[Float]): Array[Float] = Array(0f)

  private def diarizeSingleClip(
      annotationAudio: AnnotationAudio,
      options: DiarizationOptions,
      priorState: ClusterState,
      embed: Array[Float] => Array[Float] = runEmbeddingModel)
      : (Seq[Annotation], ClusterState) = {

    val samples = finiteSamples(annotationAudio.result)
    val collected = segmentAndEmbed(samples, options, embed)

    val (clustered, state) = SpeakerClustering.cluster(
      collected.turns,
      numSpeakers = options.numSpeakers,
      minSpeakers = options.minSpeakers,
      maxSpeakers = options.maxSpeakers,
      threshold = options.clusteringThreshold,
      priorState = priorState,
      forceExactCount = options.forceExactSpeakerCount,
      // Sub-second voiceprints are too noisy to found a speaker; they still get the nearest label.
      minSeedDurationMs = math.max(1000, math.round(options.minSegmentDurationSeconds * 1000)))

    // Join one speaker's back-to-back pieces: a cut at a suspected speaker change that got the
    // same label on both sides, and pauses up to minDurationOff. Done after clustering, so it
    // never changes who a piece is assigned to. A joined turn never grows past what the ASR
    // model can take in one go.
    val joinGapMs = math.round(options.minDurationOffSeconds * 1000)
    val maxJoinedMs =
      if (options.maxAsrClipSeconds > 0) math.round(options.maxAsrClipSeconds * 1000)
      else Int.MaxValue
    val groups = clustered.foldLeft(Vector.empty[Vector[ClusteredTurn]]) { (acc, ct) =>
      acc.lastOption match {
        case Some(g)
            if g.last.speakerLabel == ct.speakerLabel &&
              ct.turn.beginMs - g.last.turn.endMs <= joinGapMs &&
              ct.turn.endMs - g.head.turn.beginMs <= maxJoinedMs =>
          acc.init :+ (g :+ ct)
        case _ => acc :+ Vector(ct)
      }
    }

    val speakerAnnotations = groups.map { group =>
      def durationMs(c: ClusteredTurn) = (c.turn.endMs - c.turn.beginMs).toDouble
      val turn = group.head.turn
        .copy(endMs = group.last.turn.endMs, embedding = group.maxBy(durationMs).turn.embedding)
      val ct = ClusteredTurn(
        turn,
        group.head.speakerLabel,
        group.map(c => c.confidence * durationMs(c)).sum / math.max(
          1.0,
          group.map(durationMs).sum))
      val (transcript, transcriptionError) =
        if (options.transcribe) transcribeTurn(samples, ct.turn, options) else ("", None)
      val isShort =
        if (group.length == 1) collected.shortSegmentById.getOrElse(turn.id, false)
        else (turn.endMs - turn.beginMs) / 1000.0 < options.minSegmentDurationSeconds
      val reportedConfidence = if (isShort) ct.confidence * 0.5 else ct.confidence
      val isOverlap = group.exists(c => collected.overlapById.getOrElse(c.turn.id, false))
      val baseMetadata = annotationAudio.metadata ++ Map(
        // String.format with an explicit Locale, not the f"..." interpolator (which uses the
        // JVM default locale). Under a comma-decimal locale (e.g. de_DE) f"$x%.4f" would emit
        // "0,9644", which is not parseable as a float by any caller expecting this field.
        "confidence" -> String.format(
          java.util.Locale.US,
          "%.4f",
          Double.box(reportedConfidence)),
        "overlap" -> isOverlap.toString,
        "channel" -> "0")
      // The embedding model only produces one blended voice-print for an overlapping crop, so
      // this can't resolve to two confident global labels like normal clustering. Surface the
      // segmentation model's local-slot pairing instead of fabricating a second speaker.
      val withOverlapClass = group
        .flatMap(c => collected.overlapClassById.get(c.turn.id))
        .headOption
        .filter(_ => isOverlap)
        .map(cls => baseMetadata + ("overlapClasses" -> cls))
        .getOrElse(baseMetadata)
      val withTranscript =
        if (transcript.nonEmpty) withOverlapClass + ("transcript" -> transcript)
        else withOverlapClass
      val metadata = transcriptionError
        .map(err => withTranscript + ("transcriptionError" -> err))
        .getOrElse(withTranscript)
      new Annotation(
        annotatorType = AnnotatorType.SPEAKER,
        begin = ct.turn.beginMs,
        end = ct.turn.endMs,
        result = ct.speakerLabel,
        metadata = metadata,
        embeddings = if (options.persistEmbeddings) ct.turn.embedding else Array.emptyFloatArray)
    }

    // Audio a model failed on has no turn, so without this it would look exactly like silence:
    // surface it as an UNKNOWN sentinel instead.
    val errorAnnotations = collected.failedRanges.map { case (beginMs, endMs, error) =>
      new Annotation(
        annotatorType = AnnotatorType.SPEAKER,
        begin = beginMs,
        end = endMs,
        result = "UNKNOWN",
        metadata = annotationAudio.metadata ++ Map(
          "confidence" -> "0.0000",
          "overlap" -> "false",
          "channel" -> "0",
          "error" -> error))
    }

    val secondaryAnnotations =
      if (options.includeOverlappedSpeakers)
        secondSpeakerAnnotations(
          annotationAudio,
          samples.length,
          options,
          collected.windows,
          speakerAnnotations)
      else Seq.empty[Annotation]

    val allAnnotations = (speakerAnnotations ++ secondaryAnnotations ++ errorAnnotations)
      .sortBy(a => (a.begin, a.end))

    // Audio that some windows failed on and others covered is still diarized, only from fewer
    // votes: say so on every turn.
    val annotations =
      if (collected.segmentationFailureCount > 0) {
        val warning =
          s"${collected.segmentationFailureCount} analysis window(s) failed during " +
            "segmentation; some speech in this clip may be missing from the output"
        allAnnotations.map(a =>
          a.copy(metadata = a.metadata + ("segmentationWarning" -> warning)))
      } else allAnnotations

    (annotations, state)
  }

  /** One extra turn wherever the segmentation windows hear two people, for the one who isn't
    * already named by `turns`. These have no transcript or embedding: the audio is a mix of both
    * voices, and Whisper on it would repeat the other turn's words.
    */
  private def secondSpeakerAnnotations(
      annotationAudio: AnnotationAudio,
      numSamples: Int,
      options: DiarizationOptions,
      windows: Seq[(Int, Array[Int])],
      turns: Seq[Annotation]): Seq[Annotation] = {
    val cell = math.max(1, samplingRate / 100)
    val labels = turns.map(_.result).distinct
    val primary = Array.fill((numSamples + cell - 1) / cell)(-1)
    turns.foreach { a =>
      val from = (a.begin.toLong * samplingRate / 1000 / cell).toInt
      val to = math.min(primary.length, (a.end.toLong * samplingRate / 1000 / cell).toInt)
      if (to > from) java.util.Arrays.fill(primary, from, to, labels.indexOf(a.result))
    }
    val windowSize = math.max(1, (options.windowDurationSeconds * samplingRate).toInt)
    SpeakerDiarization
      .secondSpeakerRuns(
        windows,
        primary,
        labels.length,
        cell,
        windowSize,
        minCells = math.ceil(options.minDurationOnSeconds * samplingRate / cell).toInt)
      .map { case (from, to, label, share) =>
        new Annotation(
          annotatorType = AnnotatorType.SPEAKER,
          begin = toMillis(from.toLong * cell),
          end = toMillis(math.min(numSamples.toLong, to.toLong * cell)),
          result = labels(label),
          metadata = annotationAudio.metadata ++ Map(
            "confidence" -> String.format(java.util.Locale.US, "%.4f", Double.box(share)),
            "overlap" -> "true",
            "channel" -> "0",
            "secondarySpeaker" -> "true"))
      }
  }

  /** Runs the segmentation model over sliding windows, aggregates the per-frame output into
    * onset/offset-delimited turns, and embeds them via [[runEmbeddingModel]].
    *
    * Long audio is windowed one `maxChunkDurationSeconds` chunk at a time, but every chunk adds
    * to the same speech curve and turns are only read off it at the end. A chunk boundary can
    * therefore neither cut a turn nor detect it twice.
    */
  private def segmentAndEmbed(
      samples: Array[Float],
      options: DiarizationOptions,
      embed: Array[Float] => Array[Float] = runEmbeddingModel): CollectedTurns = {

    val windowSize = math.max(1, (options.windowDurationSeconds * samplingRate).toInt)
    val stepSize = math.max(1, (options.stepDurationSeconds * samplingRate).toInt)
    val n = samples.length
    if (n < math.max(1, samplingRate / 10))
      return CollectedTurns(Seq.empty, Map.empty, Map.empty, Map.empty, Seq.empty, 0)

    val windows = new ArrayBuffer[(Int, Array[Int])]()

    // Model output is aggregated on a 10ms grid rather than per sample: per-sample Double
    // arrays cost ~200MB for 5 minutes of audio.
    val cell = math.max(1, samplingRate / 100)
    val numCells = (n + cell - 1) / cell
    val activitySum = new Array[Double](numCells)
    val overlapSum = new Array[Double](numCells)
    // Sums of the 3 pairwise-overlap classes, so an overlapping turn can report which pair was
    // detected, not just that overlap happened.
    val overlapClassSums = Array.fill(3)(new Array[Double](numCells))
    val coverage = new Array[Int](numCells)
    // Local speaker slots are only consistent within one window, so windows vote on *where* the
    // dominant speaker switches, never on who is speaking.
    val changeVotes = new Array[Int](numCells)
    val windowCoverage = new Array[Int](numCells)
    var segmentationFailureCount = 0

    val chunkSize = math.max(1L, (options.maxChunkDurationSeconds.toDouble * samplingRate).toLong)
    val context =
      math.min(chunkSize / 2, (options.chunkOverlapSeconds.toDouble * samplingRate).toLong)
    val windowStarts = (0L until n.toLong by chunkSize).iterator.flatMap { chunkStart =>
      val from = math.max(0L, chunkStart - context).toInt
      val to = math.min(n.toLong, chunkStart + chunkSize + context).toInt
      // Up to and including the first window that reaches the end of the chunk.
      from to (from + math.max(0, to - from - windowSize + stepSize - 1) / stepSize * stepSize) by
        stepSize
    }
    windowStarts.foreach { windowStart =>
      // copyOfRange zero-pads past the end: the model is trained on fixed-length windows.
      val window =
        java.util.Arrays.copyOfRange(samples, windowStart, windowStart + windowSize)
      val frames = runSegmentationModel(window)
      if (frames.isEmpty) segmentationFailureCount += 1
      else if (options.includeOverlappedSpeakers)
        windows += ((windowStart, frames.map(_.speakers)))
      val frameSamples = windowSize.toDouble / math.max(1, frames.length)
      var prevSpeaker = -1
      var f = 0
      while (f < frames.length && windowStart + (f * frameSamples).toInt < n) {
        val frame = frames(f)
        val from = windowStart + (f * frameSamples).toInt
        val to = math.min(n, windowStart + ((f + 1) * frameSamples).toInt)
        var c = from / cell
        while (c <= math.max(from, to - 1) / cell) {
          activitySum(c) += frame.speech
          overlapSum(c) += frame.overlap
          var k = 0
          while (k < 3) {
            overlapClassSums(k)(c) += frame.overlapClasses(k)
            k += 1
          }
          coverage(c) += 1
          c += 1
        }
        // Silence and overlap frames keep the last speaker, so a change that happens across
        // them is still counted.
        if (frame.dominantSpeaker >= 0) {
          if (prevSpeaker >= 0 && frame.dominantSpeaker != prevSpeaker)
            changeVotes(from / cell) += 1
          prevSpeaker = frame.dominantSpeaker
        }
        f += 1
      }
      var c = windowStart / cell
      while (c <= (math.min(n, windowStart + windowSize) - 1) / cell) {
        windowCoverage(c) += 1
        c += 1
      }
    }

    def cellRuns(in: Int => Boolean): Seq[(Int, Int)] = {
      val runs = new ArrayBuffer[(Int, Int)]()
      var c = 0
      while (c < numCells) {
        if (in(c)) {
          val start = c
          while (c < numCells && in(c)) c += 1
          runs += ((start, c))
        } else c += 1
      }
      runs.toSeq
    }

    val isSpeech = new Array[Boolean](numCells)
    var active = false
    var i = 0
    while (i < numCells) {
      val activity = activitySum(i) / math.max(1, coverage(i))
      if (!active && activity >= options.onsetThreshold) active = true
      else if (active && activity < options.offsetThreshold) active = false
      isSpeech(i) = active
      i += 1
    }

    val minDurationOnSamples = (options.minDurationOnSeconds * samplingRate).toInt

    // A speech region with no pause in it can still hold several speakers: cut it wherever the
    // segmentation windows agree the dominant speaker switched.
    val changeCells = SpeakerDiarization.speakerChangeCells(changeVotes, windowCoverage)
    // Pieces shorter than minSegmentDuration can't found a speaker in clustering anyway, so a
    // cut that would create one is more likely noise than a real change.
    val minPieceCells =
      math.max(samplingRate / 4, (options.minSegmentDurationSeconds * samplingRate).toInt) / cell
    // minDurationOn applies to the final turns, after the cuts, so a cut can't leave a turn
    // shorter than it in the output.
    val finalTurns = cellRuns(isSpeech(_))
      .flatMap { case (s, e) =>
        val bounds = ArrayBuffer(s)
        changeCells.foreach { c =>
          if (c - bounds.last >= minPieceCells && e - c >= minPieceCells) bounds += c
        }
        (bounds :+ e).sliding(2).map(b => (b(0) * cell, math.min(n, b(1) * cell)))
      }
      .filter { case (s, e) => e - s >= minDurationOnSamples }

    val turns = new ArrayBuffer[SpeakerTurn]()
    val overlapFlags = scala.collection.mutable.Map.empty[String, Boolean]
    val overlapClasses = scala.collection.mutable.Map.empty[String, String]
    val shortSegmentFlags = scala.collection.mutable.Map.empty[String, Boolean]
    val failedRanges = new ArrayBuffer[(Int, Int, String)]()
    cellRuns(coverage(_) == 0).foreach { case (from, to) =>
      val (beginMs, endMs) =
        (toMillis(from.toLong * cell), toMillis(math.min(n.toLong, to.toLong * cell)))
      failedRanges += ((beginMs, endMs, "segmentation_failed"))
    }
    finalTurns.zipWithIndex.foreach { case ((startSample, endSample), idx) =>
      val clip = samples.slice(startSample, endSample)
      // The ResNet embedding model returns NaN for fewer than 9 fbank frames (~105ms). Shorter
      // blips are threshold flicker, not speech turns; reporting them as embedding failures
      // would be misleading.
      if (clip.length >= samplingRate * 105 / 1000) {
        val embedding = embed(cropToMaxSeconds(clip, options.maxEmbeddingClipSeconds))
        val beginMs = toMillis(startSample.toLong)
        val endMs = toMillis(endSample.toLong)
        if (embedding.nonEmpty) {
          val firstCell = startSample / cell
          val endCell = (endSample + cell - 1) / cell
          def meanOverCells(sums: Array[Double]): Double =
            (firstCell until endCell).map(c => sums(c) / math.max(1, coverage(c))).sum /
              (endCell - firstCell)
          val meanOverlap = meanOverCells(overlapSum)
          val id = s"turn-$idx"
          turns += SpeakerTurn(id, beginMs, endMs, embedding)
          val isOverlap = meanOverlap >= options.overlapDetectionThreshold
          overlapFlags(id) = isOverlap
          if (isOverlap) {
            val meanClassProbs = overlapClassSums.map(sums => meanOverCells(sums).toFloat)
            val bestClassIdx = LinAlg.argmax(meanClassProbs)
            overlapClasses(id) = SpeakerDiarization.overlapClassNames(bestClassIdx)
          }
          val durationSeconds = (endSample - startSample).toDouble / samplingRate
          shortSegmentFlags(id) = durationSeconds < options.minSegmentDurationSeconds
        } else {
          failedRanges += ((beginMs, endMs, "embedding_failed"))
        }
      }
    }
    CollectedTurns(
      turns.toSeq,
      overlapFlags.toMap,
      overlapClasses.toMap,
      shortSegmentFlags.toMap,
      failedRanges.toSeq,
      segmentationFailureCount,
      windows.toSeq)
  }

  private def validateAsrToken(
      token: Option[String],
      kind: String,
      model: Whisper): Option[String] =
    token.filter { t =>
      val known = model.isMultilingual && model.tokenInVocabulary(t)
      if (!known)
        logger.warn(
          s"asr$kind '$t' is not supported by the loaded ASR model; ignoring it and letting " +
            "the model use its default instead.")
      known
    }

  /** @return
    *   the transcript text, and `Some(message)` if transcribing all or part of the turn failed
    */
  private def transcribeTurn(
      fullClipSamples: Array[Float],
      turn: SpeakerTurn,
      options: DiarizationOptions): (String, Option[String]) = {
    whisper match {
      case None => ("", None)
      case Some(model) =>
        val startSample = math.max(0, (turn.beginMs / 1000.0 * samplingRate).toInt)
        val endSample =
          math.min(fullClipSamples.length, (turn.endMs / 1000.0 * samplingRate).toInt)
        if (endSample <= startSample) ("", None)
        else {
          val pieces = SpeakerDiarization
            .asrPieces(
              fullClipSamples,
              startSample,
              endSample,
              SpeakerDiarization.asrPieceSamples(
                options.maxAsrClipSeconds,
                samplingRate,
                model.preprocessor.n_samples))
            .map { case (from, to) =>
              val crop = fullClipSamples.slice(from, to)
              Try(transcribeClip(model, crop, options)) match {
                case Success(text) => (text, None)
                case Failure(e: Exception) =>
                  val message = Option(e.getMessage).getOrElse(e.getClass.getSimpleName)
                  logger.warn(s"Failed to transcribe part of a speaker turn: $message")
                  ("", Some(message))
                case Failure(e) => throw e
              }
            }
          (pieces.map(_._1).filter(_.nonEmpty).mkString(" "), pieces.flatMap(_._2).headOption)
        }
    }
  }

  private def transcribeClip(
      model: Whisper,
      clip: Array[Float],
      options: DiarizationOptions): String =
    model
      .generateFromAudio(
        batchAudio = Seq(AnnotationAudio(AnnotatorType.AUDIO, clip, Map.empty)),
        batchSize = 1,
        // Greedy decoding. For other decoding settings, run WhisperForCTC on the turns.
        maxOutputLength = 448,
        minOutputLength = 0,
        doSample = false,
        beamSize = 1,
        numReturnSequences = 1,
        temperature = 1.0,
        topK = 1,
        topP = 1.0,
        repetitionPenalty = 1.0,
        noRepeatNgramSize = 0,
        randomSeed = None,
        task = validateAsrToken(options.asrTask, "Task", model),
        language = validateAsrToken(options.asrLanguage, "Language", model),
        outputTimestamps = false)
      .headOption
      .flatMap(_.headOption)
      .map(_.result.trim)
      .getOrElse("")

  /** Runs the segmentation model on one window; returns one [[SegmentationFrame]] per output
    * frame, or an empty array if inference failed.
    */
  private def runSegmentationModel(window: Array[Float]): Array[SegmentationFrame] = {
    val (session, env) = segmentationWrapper.getSession(onnxSessionOptions)
    val inputTensor = OnnxTensor.createTensor(env, Array(Array(window)))
    try {
      val results = session.run(Map("input_values" -> inputTensor).asJava)
      try {
        val outputTensor = results.get("logits").get().asInstanceOf[OnnxTensor]
        val shape = outputTensor.getInfo.getShape
        val numFrames = shape(1).toInt
        val numClasses = shape(2).toInt
        val flat = outputTensor.getFloatBuffer.array()

        Array.tabulate(numFrames) { f =>
          val probs = LinAlg.softmax(flat.slice(f * numClasses, (f + 1) * numClasses))
          // Powerset classes: 0 = silence, 1-3 = one local speaker, 4-6 = two at once.
          val best = LinAlg.argmax(probs)
          val dominantSpeaker =
            if (best == 0) SegmentationFrame.Silence
            else if (best <= 3 && numClasses >= 4) best - 1
            else SegmentationFrame.Overlap
          if (numClasses >= 7)
            SegmentationFrame(
              1.0f - probs(0),
              probs(4) + probs(5) + probs(6),
              Array(probs(4), probs(5), probs(6)),
              dominantSpeaker,
              SpeakerDiarization.powersetSpeakers(best))
          else
            SegmentationFrame(
              1.0f - probs(0),
              0.0f,
              Array(0.0f, 0.0f, 0.0f),
              dominantSpeaker,
              SpeakerDiarization.powersetSpeakers(best))
        }
      } finally if (results != null) results.close()
    } catch {
      case e: Exception =>
        logger.error(s"Segmentation model inference failed: ${e.getMessage}", e)
        Array.empty[SegmentationFrame]
    } finally {
      inputTensor.close()
    }
  }

  /** Returns one embedding vector for `clip`, or an empty array if inference failed or produced a
    * non-finite (NaN/Infinity) value. Never a corrupt embedding, since one would silently poison
    * every cluster it later merges into.
    */
  private def runEmbeddingModel(clip: Array[Float]): Array[Float] = {
    val features = KaldiFbank.extractNormalizedFeatures(clip, sampleFrequency = samplingRate)
    if (features.isEmpty) return Array.emptyFloatArray

    val (session, env) = embeddingWrapper.getSession(onnxSessionOptions)
    val inputTensor = OnnxTensor.createTensor(env, Array(features))
    try {
      val results = session.run(Map("feats" -> inputTensor).asJava)
      val embedding =
        try {
          results.get("embs").get().asInstanceOf[OnnxTensor].getFloatBuffer.array()
        } finally if (results != null) results.close()
      if (embedding.exists(v => v.isNaN || v.isInfinite)) {
        logger.error(
          s"Embedding model produced a non-finite value for a ${clip.length}-sample clip; " +
            "discarding it rather than risking corrupting clustering.")
        Array.emptyFloatArray
      } else embedding
    } catch {
      case e: Exception =>
        logger.error(s"Embedding model inference failed: ${e.getMessage}", e)
        Array.empty[Float]
    } finally {
      inputTensor.close()
    }
  }
}

/** One segmentation-model output frame.
  *
  * @param speech
  *   probability that anyone is speaking
  * @param overlap
  *   summed probability of the 3 pairwise-overlap classes
  * @param overlapClasses
  *   the 3 pairwise-overlap class probabilities, in [[SpeakerDiarization.overlapClassNames]]
  *   order (all zero for a model with fewer than 7 classes)
  * @param dominantSpeaker
  *   the window-local speaker slot (0-2) if the most likely class is a single speaker, else
  *   [[SegmentationFrame.Silence]] or [[SegmentationFrame.Overlap]]
  */
private[ai] case class SegmentationFrame(
    speech: Float,
    overlap: Float,
    overlapClasses: Array[Float],
    dominantSpeaker: Int,
    speakers: Int = 0)

private[ai] object SegmentationFrame {
  val Silence: Int = -1
  val Overlap: Int = -2
}

private[johnsnowlabs] object SpeakerDiarization {

  /** Most samples to give Whisper at once: `maxAsrClipSeconds` (`0` = no limit of its own), but
    * never more than the model's input window, since it ignores anything past that.
    */
  def asrPieceSamples(maxAsrClipSeconds: Float, samplingRate: Int, modelWindow: Int): Int = {
    val limit = (maxAsrClipSeconds * samplingRate).toInt
    if (limit > 0) math.min(math.max(limit, samplingRate / 10), modelWindow) else modelWindow
  }

  /** Splits `[start, end)` into pieces of at most `maxSamples`, cutting in the quietest spot of
    * the last third of each piece so words stay whole.
    */
  def asrPieces(samples: Array[Float], start: Int, end: Int, maxSamples: Int): Seq[(Int, Int)] = {
    val frame = math.max(1, math.min(1600, maxSamples / 6)) // 100ms at 16kHz
    val pieces = ArrayBuffer[(Int, Int)]()
    var from = start
    while (end - from > maxSamples) {
      val limit = from + maxSamples
      val cut = (limit - maxSamples / 3 to limit - frame by math.max(1, frame / 4)).minBy { f =>
        var energy = 0.0
        var i = f
        while (i < f + frame) { energy += samples(i).toDouble * samples(i); i += 1 }
        energy
      } + frame / 2
      pieces += ((from, cut))
      from = cut
    }
    (pieces :+ ((from, end))).toSeq
  }

  /** Returns the cells where a speaker change happened: where at least half the windows covering
    * a cell saw their dominant local speaker switch within `radius` cells of it (votes from
    * different windows land a few frames apart), keeping only the strongest cell of each run.
    */
  def speakerChangeCells(
      votes: Array[Int],
      windowCoverage: Array[Int],
      radius: Int = 25): Seq[Int] = {
    val prefix = votes.scanLeft(0)(_ + _)
    val score = Array.tabulate(votes.length) { c =>
      val near = prefix(math.min(votes.length, c + radius + 1)) - prefix(math.max(0, c - radius))
      near.toDouble / math.max(1, windowCoverage(c))
    }
    val changes = ArrayBuffer[Int]()
    var c = 0
    while (c < score.length) {
      if (score(c) >= 0.5) {
        // The windowed sum is flat around its peak: take the middle of the top plateau.
        var firstBest = c
        var lastBest = c
        while (c < score.length && score(c) >= 0.5) {
          if (score(c) > score(firstBest)) { firstBest = c; lastBest = c }
          else if (score(c) == score(firstBest)) lastBest = c
          c += 1
        }
        changes += (firstBest + lastBest) / 2
      } else c += 1
    }
    changes.toSeq
  }

  /** Names of the segmentation model's 3 pairwise-overlap powerset classes, indices 4-6 of its
    * 7-class output, in that order.
    */
  /** The window-local speaker slots (one bit each) of a powerset class: silence, slots 0, 1, 2,
    * then the pairs 0+1, 0+2, 1+2.
    */
  def powersetSpeakers(powersetClass: Int): Int =
    Array(0, 1, 2, 4, 3, 5, 6).lift(powersetClass).getOrElse(0)

  /** Where the windows hear two people, who the second one is. Speaker slots only mean something
    * inside their own window, so each window first matches its slots to the labels in `primary`
    * by the audio where only that slot talks.
    *
    * @param windows
    *   start sample of each window and the speaker slots (one bit each) of each of its frames
    * @param primary
    *   per cell, the label already given to that audio, or -1
    * @return
    *   begin cell, end cell, label, and the share of the two-voice windows that named it
    */
  def secondSpeakerRuns(
      windows: Seq[(Int, Array[Int])],
      primary: Array[Int],
      numLabels: Int,
      cell: Int,
      windowSize: Int,
      minCells: Int = 0): Seq[(Int, Int, Int, Double)] = {
    val numCells = primary.length
    val coverage = new Array[Int](numCells)
    val twoVoices = new Array[Int](numCells)
    val votes = Array.fill(numLabels)(new Array[Int](numCells))
    windows.foreach { case (start, frames) =>
      val first = start / cell
      val last = math.min(numCells, first + windowSize / cell)
      val slots = Array.tabulate(math.max(0, last - first)) { i =>
        frames(math.min(frames.length - 1, ((i + 0.5) * cell * frames.length / windowSize).toInt))
      }
      val together = Array.ofDim[Int](3, numLabels)
      for (i <- slots.indices; slot <- 0 until 3 if slots(i) == (1 << slot)) {
        val label = primary(first + i)
        if (label >= 0) together(slot)(label) += 1
      }
      val labelOf = Array.fill(3)(-1)
      var matched = true
      while (matched) {
        val candidates = for {
          slot <- 0 until 3 if labelOf(slot) < 0
          label <- 0 until numLabels if !labelOf.contains(label) && together(slot)(label) > 0
        } yield (slot, label)
        matched = candidates.nonEmpty
        if (matched) {
          val (slot, label) = candidates.maxBy { case (s, l) => together(s)(l) }
          labelOf(slot) = label
        }
      }
      for (i <- slots.indices) {
        coverage(first + i) += 1
        if (Integer.bitCount(slots(i)) > 1) {
          twoVoices(first + i) += 1
          for (slot <- 0 until 3 if (slots(i) & (1 << slot)) != 0 && labelOf(slot) >= 0)
            votes(labelOf(slot))(first + i) += 1
        }
      }
    }

    val second = Array.tabulate(numCells) { c =>
      val heard = primary(c) >= 0 && twoVoices(c) > 0 && 2 * twoVoices(c) >= coverage(c)
      val others = (0 until numLabels).filter(l => l != primary(c) && heard && votes(l)(c) > 0)
      if (others.isEmpty) -1 else others.maxBy(votes(_)(c))
    }
    val runs = new ArrayBuffer[(Int, Int, Int, Double)]()
    var c = 0
    while (c < numCells) {
      val label = second(c)
      val begin = c
      while (c < numCells && second(c) == label) c += 1
      // Under 100ms is flicker between windows, not someone talking.
      if (label >= 0 && c - begin >= math.max(10, minCells)) {
        val share =
          (begin until c).map(i => votes(label)(i).toDouble / twoVoices(i)).sum / (c - begin)
        runs += ((begin, c, label, share))
      }
    }
    runs.toSeq
  }

  /** Silences the parts of `channel` where `other` is speaking and more than `thresholdDb`
    * louder. That is the other person leaking into this microphone, which the speech detector
    * can't tell from speech: it is as sure of a voice 40dB down as of a loud one. Loudness is
    * compared over 100ms, so that a quieter person talking at the same time keeps their words.
    *
    * @param otherSpeechMs
    *   begin and end of the speech detected on `other`
    */
  def muteCrosstalk(
      channel: Array[Float],
      other: Array[Float],
      samplingRate: Int,
      thresholdDb: Float,
      otherSpeechMs: Seq[(Int, Int)]): Array[Float] = {
    val frame = math.max(1, samplingRate / 50)
    val numFrames = (channel.length + frame - 1) / frame
    def energy(x: Array[Float]): Array[Double] = Array.tabulate(numFrames) { f =>
      var sum = 0.0
      var i = f * frame
      val end = math.min(x.length, i + frame)
      while (i < end) {
        sum += x(i).toDouble * x(i)
        i += 1
      }
      sum
    }
    val (own, theirs) = (energy(channel), energy(other))
    // A leak starts a little before the detector notices the voice and trails a little after.
    val framesPerMs = samplingRate / 1000.0 / frame
    val speaking = new Array[Boolean](numFrames)
    otherSpeechMs.foreach { case (beginMs, endMs) =>
      val from = math.max(0, ((beginMs - 200) * framesPerMs).toInt)
      val to = math.min(numFrames, math.ceil((endMs + 200.0) * framesPerMs).toInt)
      if (to > from) java.util.Arrays.fill(speaking, from, to, true)
    }
    val ratio = math.pow(10, thresholdDb / 10.0)
    val muted = channel.clone()
    for (f <- 0 until numFrames) {
      val window = math.max(0, f - 2) until math.min(numFrames, f + 3)
      if (speaking(f) && window.map(own).sum * ratio < window.map(theirs).sum)
        java.util.Arrays.fill(muted, f * frame, math.min(muted.length, (f + 1) * frame), 0f)
    }
    muted
  }

  val overlapClassNames: Array[String] =
    Array("SPEAKERS_1_AND_2", "SPEAKERS_1_AND_3", "SPEAKERS_2_AND_3")
}
