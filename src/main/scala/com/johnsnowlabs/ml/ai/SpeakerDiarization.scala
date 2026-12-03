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

/** Options controlling one `SpeakerDiarization.diarize` call. */
case class DiarizationOptions(
    windowDurationSeconds: Float = 10.0f,
    stepDurationSeconds: Float = 1.0f,
    onsetThreshold: Float = 0.5f,
    offsetThreshold: Float = 0.5f,
    minDurationOnSeconds: Float = 0.0f,
    minDurationOffSeconds: Float = 0.0f,
    minSegmentDurationSeconds: Float = 0.5f,
    numSpeakers: Option[Int] = None,
    minSpeakers: Int = 1,
    maxSpeakers: Int = 20,
    clusteringThreshold: Double = 0.5,
    maxChunkDurationSeconds: Float = 300.0f,
    channelMode: String = "mono",
    transcribe: Boolean = false,
    asrMaxOutputLength: Int = 448,
    asrMinOutputLength: Int = 0,
    asrDoSample: Boolean = false,
    asrBeamSize: Int = 1,
    asrNumReturnSequences: Int = 1,
    asrTemperature: Double = 1.0,
    asrTopK: Int = 1,
    asrTopP: Double = 1.0,
    asrRepetitionPenalty: Double = 1.0,
    asrNoRepeatNgramSize: Int = 0,
    asrRandomSeed: Option[Long] = None,
    asrTask: Option[String] = None,
    asrLanguage: Option[String] = None,
    priorState: ClusterState = ClusterState.empty,
    overlapDetectionThreshold: Double = 0.3,
    chunkOverlapSeconds: Float = 2.0f,
    persistEmbeddings: Boolean = false,
    forceExactSpeakerCount: Boolean = true,
    maxEmbeddingClipSeconds: Float = 30.0f,
    maxAsrClipSeconds: Float = 30.0f)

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

  private def offsetMillis(baseMs: Int, sampleOffsetWithinChunk: Long): Int =
    validateMillis(
      baseMs.toLong + math.round(sampleOffsetWithinChunk.toDouble / samplingRate * 1000))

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
      priorState = ClusterState.empty)
    val perChannel = batchAudio.zipWithIndex.map { case (audio, channelIdx) =>
      val turns =
        if (audio.result.isEmpty) Seq.empty[Annotation]
        else diarizeSingleClip(audio, oneSpeaker, ClusterState.empty)._1
      turns.map { a =>
        val label = if (a.result == "UNKNOWN") a.result else f"SPEAKER_$channelIdx%02d"
        a.copy(
          result = label,
          metadata = a.metadata - "overlapClasses" + ("channel" -> channelIdx.toString) +
            ("confidence" -> (if (label == "UNKNOWN") "0.0000" else "1.0000")))
      }
    }
    def crossTalk(a: Annotation, others: Seq[Annotation]): Boolean =
      others.exists(o => o.result != "UNKNOWN" && o.begin < a.end && a.begin < o.end)
    val row = perChannel.zipWithIndex
      .flatMap { case (turns, idx) =>
        val others = perChannel(1 - idx)
        turns.map(a =>
          a.copy(metadata = a.metadata + ("overlap" -> crossTalk(a, others).toString)))
      }
      .sortBy(a => (a.begin, a.end))
    (Seq(row), ClusterState.empty)
  }

  private case class CollectedTurns(
      turns: Seq[SpeakerTurn],
      overlapById: Map[String, Boolean],
      overlapClassById: Map[String, String],
      shortSegmentById: Map[String, Boolean],
      failedEmbeddingRanges: Seq[(Int, Int)],
      segmentationFailureCount: Int)

  private def diarizeSingleClip(
      annotationAudio: AnnotationAudio,
      options: DiarizationOptions,
      priorState: ClusterState): (Seq[Annotation], ClusterState) = {

    // A single NaN or Infinity spreads through every model window it lands in: 200 NaN
    // samples in a minute of speech used to turn the whole minute into one unusable turn.
    val badSamples = annotationAudio.result.count(v => v.isNaN || v.isInfinite)
    val samples =
      if (badSamples == 0) annotationAudio.result
      else {
        logger.warn(s"Replacing $badSamples NaN/Infinity audio sample(s) with silence")
        annotationAudio.result.map(v => if (v.isNaN || v.isInfinite) 0f else v)
      }
    val collected = collectStitchedTurns(samples, options)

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

    // A cut at a suspected speaker change that ended up with the same label on both sides was a
    // false alarm: rejoin those pieces so callers (and the ASR model) see one turn.
    val groups = clustered.foldLeft(Vector.empty[Vector[ClusteredTurn]]) { (acc, ct) =>
      acc.lastOption match {
        case Some(g)
            if g.last.speakerLabel == ct.speakerLabel && g.last.turn.endMs == ct.turn.beginMs =>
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

    // A failed-embedding region is dropped from clustering, so without this it would vanish
    // indistinguishably from real silence - surface it as an UNKNOWN sentinel instead.
    val errorAnnotations = collected.failedEmbeddingRanges.map { case (beginMs, endMs) =>
      new Annotation(
        annotatorType = AnnotatorType.SPEAKER,
        begin = beginMs,
        end = endMs,
        result = "UNKNOWN",
        metadata = annotationAudio.metadata ++ Map(
          "confidence" -> "0.0000",
          "overlap" -> "false",
          "channel" -> "0",
          "error" -> "embedding_failed"))
    }

    val allAnnotations = (speakerAnnotations ++ errorAnnotations).sortBy(a => (a.begin, a.end))

    // A segmentation-model failure degrades the speech-activity curve rather than raising per
    // turn, so it can only be surfaced as a row-level warning rather than pinned to a range.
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

  /** Merges two turns into one spanning their combined time range: re-embeds the merged audio
    * span (falling back to `a`'s original embedding if re-embedding fails or yields an empty
    * clip), and unions their `overlapById`/`overlapClassById`/`shortSegmentById` flags under the
    * merged id. Mutates the three maps in place with the merged turn's entries.
    */
  private def mergeTurns(
      a: SpeakerTurn,
      b: SpeakerTurn,
      samples: Array[Float],
      options: DiarizationOptions,
      overlapById: scala.collection.mutable.Map[String, Boolean],
      overlapClassById: scala.collection.mutable.Map[String, String],
      shortSegmentById: scala.collection.mutable.Map[String, Boolean]): SpeakerTurn = {
    val mergedBeginMs = math.min(a.beginMs, b.beginMs)
    val mergedEndMs = math.max(a.endMs, b.endMs)
    val mergedBeginSample = math.round(mergedBeginMs / 1000.0 * samplingRate).toInt
    val mergedEndSample = math.round(mergedEndMs / 1000.0 * samplingRate).toInt
    val clip =
      samples.slice(math.max(0, mergedBeginSample), math.min(samples.length, mergedEndSample))
    val reembedded =
      if (clip.nonEmpty)
        runEmbeddingModel(cropToMaxSeconds(clip, options.maxEmbeddingClipSeconds))
      else Array.emptyFloatArray
    val embedding = if (reembedded.nonEmpty) reembedded else a.embedding
    val mergedId = s"${a.id}+${b.id}"
    overlapById(mergedId) =
      overlapById.getOrElse(a.id, false) || overlapById.getOrElse(b.id, false)
    overlapClassById.get(a.id).orElse(overlapClassById.get(b.id)).foreach { cls =>
      overlapClassById(mergedId) = cls
    }
    shortSegmentById(mergedId) =
      (mergedEndMs - mergedBeginMs) / 1000.0 < options.minSegmentDurationSeconds
    SpeakerTurn(mergedId, mergedBeginMs, mergedEndMs, embedding)
  }

  /** Splits `samples` into `maxChunkDurationSeconds`-sized chunks, then stitches back together
    * any turn that straddles a chunk boundary so the chunking is invisible in the returned turns.
    */
  private def collectStitchedTurns(
      samples: Array[Float],
      options: DiarizationOptions): CollectedTurns = {

    if (samples.isEmpty)
      return CollectedTurns(Seq.empty, Map.empty, Map.empty, Map.empty, Seq.empty, 0)

    val chunkSizeSamples = math.max(1, (options.maxChunkDurationSeconds * samplingRate).toInt)
    val contextSamples = math.max(
      0,
      math.min(chunkSizeSamples / 2, (options.chunkOverlapSeconds * samplingRate).toInt))
    val adjacencyGapMs = math.round(options.chunkOverlapSeconds * 1000)

    val coreRanges = new ArrayBuffer[(Int, Int)]()
    var coreCursor = 0
    while (coreCursor < samples.length) {
      val coreEnd = math.min(coreCursor + chunkSizeSamples, samples.length)
      coreRanges += ((coreCursor, coreEnd))
      coreCursor = coreEnd
    }

    val overlapById = scala.collection.mutable.Map.empty[String, Boolean]
    val overlapClassById = scala.collection.mutable.Map.empty[String, String]
    val shortSegmentById = scala.collection.mutable.Map.empty[String, Boolean]
    val resolvedTurns = new ArrayBuffer[SpeakerTurn]()
    val failedEmbeddingRanges = new ArrayBuffer[(Int, Int)]()
    var segmentationFailureCount = 0
    var pendingTrailing: Seq[SpeakerTurn] = Seq.empty

    coreRanges.zipWithIndex.foreach { case ((coreStartSample, coreEndSample), idx) =>
      val isFirst = idx == 0
      val isLast = idx == coreRanges.length - 1
      val sliceStart = math.max(0, coreStartSample - contextSamples)
      val sliceEnd = math.min(samples.length, coreEndSample + contextSamples)
      val slice = samples.slice(sliceStart, sliceEnd)

      val (
        turns,
        overlapFlags,
        overlapClasses,
        shortFlags,
        chunkFailedRanges,
        chunkSegmentationFailures) =
        segmentAndEmbed(slice, toMillis(sliceStart.toLong), options)
      overlapById ++= overlapFlags
      overlapClassById ++= overlapClasses
      shortSegmentById ++= shortFlags
      failedEmbeddingRanges ++= chunkFailedRanges
      segmentationFailureCount += chunkSegmentationFailures

      val coreStartMs = toMillis(coreStartSample.toLong)
      val coreEndMs = toMillis(coreEndSample.toLong)

      val leading = new ArrayBuffer[SpeakerTurn]()
      val interior = new ArrayBuffer[SpeakerTurn]()
      val trailing = new ArrayBuffer[SpeakerTurn]()
      turns.foreach { t =>
        if (!isFirst && t.beginMs < coreStartMs) leading += t
        else if (!isLast && t.endMs > coreEndMs) trailing += t
        else interior += t
      }

      val resolvedHere = new ArrayBuffer[SpeakerTurn]()
      val usedLeading = scala.collection.mutable.Set.empty[Int]
      val usedPending = scala.collection.mutable.Set.empty[Int]
      pendingTrailing.zipWithIndex.foreach { case (p, pIdx) =>
        var bestMatch: Option[(Int, Double)] = None
        var bestMatchOverlapsInTime = false
        leading.zipWithIndex.foreach { case (l, lIdx) =>
          if (!usedLeading.contains(lIdx)) {
            val overlapsInTime = l.beginMs < p.endMs && p.beginMs < l.endMs
            val isAdjacentOrOverlapping =
              l.beginMs <= p.endMs + adjacencyGapMs && p.beginMs <= l.endMs + adjacencyGapMs
            if (isAdjacentOrOverlapping) {
              val d = SpeakerClustering.cosineDistance(p.embedding, l.embedding)
              // Time-overlapping candidates are re-detections of the same audio, not two real
              // turns: always stitch them. Time-adjacent candidates might be two genuinely
              // distinct turns, so the distance gate still applies there.
              val viable = overlapsInTime || d <= options.clusteringThreshold
              val isBetter = bestMatch.isEmpty ||
                (overlapsInTime && !bestMatchOverlapsInTime) ||
                (overlapsInTime == bestMatchOverlapsInTime && d < bestMatch.get._2)
              if (viable && isBetter) {
                bestMatch = Some((lIdx, d))
                bestMatchOverlapsInTime = overlapsInTime
              }
            }
          }
        }
        bestMatch match {
          case Some((lIdx, _)) =>
            val l = leading(lIdx)
            usedLeading += lIdx
            usedPending += pIdx
            resolvedHere += mergeTurns(
              p,
              l,
              samples,
              options,
              overlapById,
              overlapClassById,
              shortSegmentById)
          case None => ()
        }
      }
      pendingTrailing.zipWithIndex.foreach { case (p, pIdx) =>
        if (!usedPending.contains(pIdx)) resolvedHere += p
      }
      leading.zipWithIndex.foreach { case (l, lIdx) =>
        if (!usedLeading.contains(lIdx)) resolvedHere += l
      }
      resolvedHere.foreach { t =>
        if (!isLast && t.endMs > coreEndMs) trailing += t else resolvedTurns += t
      }
      resolvedTurns ++= interior
      pendingTrailing = trailing.toSeq
    }
    resolvedTurns ++= pendingTrailing

    // The pairwise match above only catches duplicates spanning one chunk boundary; a turn
    // re-detected across 3+ chunks' overlap windows never gets compared pairwise. This final
    // full-list sweep is the backstop that catches those too.
    val (dedupedTurns, dedupedOverlapById, dedupedOverlapClassById, dedupedShortSegmentById) =
      mergeOverlappingTurns(
        resolvedTurns.toSeq,
        overlapById.toMap,
        overlapClassById.toMap,
        shortSegmentById.toMap,
        samples,
        options)

    CollectedTurns(
      dedupedTurns,
      dedupedOverlapById,
      dedupedOverlapClassById,
      dedupedShortSegmentById,
      failedEmbeddingRanges.toSeq,
      segmentationFailureCount)
  }

  /** Final backstop over the whole detected-turn list: merges any turns that overlap in time,
    * regardless of which chunk(s) originally produced them. Two turns that genuinely overlap in
    * time can never both be correct, independent speech turns fed into clustering (they are the
    * same physical audio re-detected more than once), so this always merges on time overlap
    * alone, without an embedding-distance gate (unlike the pairwise matching above, which still
    * needs that gate for merely-*adjacent*, non-overlapping candidates).
    */
  private def mergeOverlappingTurns(
      turns: Seq[SpeakerTurn],
      overlapById: Map[String, Boolean],
      overlapClassById: Map[String, String],
      shortSegmentById: Map[String, Boolean],
      samples: Array[Float],
      options: DiarizationOptions)
      : (Seq[SpeakerTurn], Map[String, Boolean], Map[String, String], Map[String, Boolean]) = {
    if (turns.isEmpty) return (turns, overlapById, overlapClassById, shortSegmentById)

    val sorted = turns.sortBy(t => (t.beginMs, t.endMs))
    val merged = new ArrayBuffer[SpeakerTurn]()
    val newOverlapById = scala.collection.mutable.Map.empty[String, Boolean] ++ overlapById
    val newOverlapClassById =
      scala.collection.mutable.Map.empty[String, String] ++ overlapClassById
    val newShortSegmentById =
      scala.collection.mutable.Map.empty[String, Boolean] ++ shortSegmentById

    var current = sorted.head
    sorted.tail.foreach { next =>
      if (next.beginMs < current.endMs) {
        current = mergeTurns(
          current,
          next,
          samples,
          options,
          newOverlapById,
          newOverlapClassById,
          newShortSegmentById)
      } else {
        merged += current
        current = next
      }
    }
    merged += current
    (merged.toSeq, newOverlapById.toMap, newOverlapClassById.toMap, newShortSegmentById.toMap)
  }

  /** Runs the segmentation model over sliding windows of one chunk, aggregates the per-frame
    * output into onset/offset-delimited turns, and embeds them via [[runEmbeddingModel]].
    *
    * @return
    *   the embedded turns; a turn-id -> overlap-detected map; a turn-id -> detected local-slot
    *   overlap-class-name map (only present for turns whose overlap crosses
    *   `overlapDetectionThreshold`); a turn-id -> below-minSegmentDurationSeconds map; the
    *   begin/end (ms) of every detected speech region whose embedding inference failed, so it can
    *   be surfaced instead of silently vanishing; and how many analysis windows failed to run
    *   through the segmentation model at all
    */
  private def segmentAndEmbed(
      chunkSamples: Array[Float],
      chunkOffsetMs: Int,
      options: DiarizationOptions): (
      Seq[SpeakerTurn],
      Map[String, Boolean],
      Map[String, String],
      Map[String, Boolean],
      Seq[(Int, Int)],
      Int) = {

    if (chunkSamples.isEmpty)
      return (Seq.empty, Map.empty, Map.empty, Map.empty, Seq.empty, 0)

    val windowSize = math.max(1, (options.windowDurationSeconds * samplingRate).toInt)
    val stepSize = math.max(1, (options.stepDurationSeconds * samplingRate).toInt)
    val n = chunkSamples.length
    if (n < math.max(1, samplingRate / 10))
      return (Seq.empty, Map.empty, Map.empty, Map.empty, Seq.empty, 0)

    // Model output is aggregated on a 10ms grid rather than per sample: per-sample Double
    // arrays cost ~200MB for a single 300s chunk.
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

    var windowStart = 0
    var lastWindow = false
    while (!lastWindow) {
      lastWindow = windowStart + windowSize >= n
      // copyOfRange zero-pads past the end: the model is trained on fixed-length windows.
      val window =
        java.util.Arrays.copyOfRange(chunkSamples, windowStart, windowStart + windowSize)
      val frames = runSegmentationModel(window)
      if (frames.isEmpty) segmentationFailureCount += 1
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
        // Silence and overlap frames keep the last speaker, so a change across a short pause
        // still gets a vote in case minDurationOff merges the two sides into one region.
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
      windowStart += stepSize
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
    val minGapSamples = (options.minDurationOffSeconds * samplingRate).toInt

    val rawTurns = new ArrayBuffer[(Int, Int)]()
    i = 0
    while (i < numCells) {
      if (isSpeech(i)) {
        val start = i
        while (i < numCells && isSpeech(i)) i += 1
        rawTurns += ((start, i))
      } else i += 1
    }

    val mergedTurns = new ArrayBuffer[(Int, Int)]()
    rawTurns.foreach { t =>
      if (mergedTurns.nonEmpty && (t._1 - mergedTurns.last._2) * cell <= minGapSamples) {
        mergedTurns(mergedTurns.length - 1) = (mergedTurns.last._1, t._2)
      } else {
        mergedTurns += t
      }
    }

    // A speech region with no pause in it can still hold several speakers: cut it wherever the
    // segmentation windows agree the dominant speaker switched.
    val changeCells = SpeakerDiarization.speakerChangeCells(changeVotes, windowCoverage)
    // Pieces shorter than minSegmentDuration can't found a speaker in clustering anyway, so a
    // cut that would create one is more likely noise than a real change.
    val minPieceCells =
      math.max(samplingRate / 4, (options.minSegmentDurationSeconds * samplingRate).toInt) / cell
    // minDurationOn applies to the final turns, after the cuts, so a cut can't leave a turn
    // shorter than it in the output.
    val finalTurns = mergedTurns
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
    val failedEmbeddingRanges = new ArrayBuffer[(Int, Int)]()
    finalTurns.zipWithIndex.foreach { case ((startSample, endSample), idx) =>
      val clip = chunkSamples.slice(startSample, endSample)
      // The ResNet embedding model returns NaN for fewer than 9 fbank frames (~105ms). Shorter
      // blips are threshold flicker, not speech turns; reporting them as embedding failures
      // would be misleading.
      if (clip.length >= samplingRate * 105 / 1000) {
        val embedding = runEmbeddingModel(cropToMaxSeconds(clip, options.maxEmbeddingClipSeconds))
        val beginMs = offsetMillis(chunkOffsetMs, startSample)
        val endMs = offsetMillis(chunkOffsetMs, endSample)
        if (embedding.nonEmpty) {
          val firstCell = startSample / cell
          val endCell = (endSample + cell - 1) / cell
          def meanOverCells(sums: Array[Double]): Double =
            (firstCell until endCell).map(c => sums(c) / math.max(1, coverage(c))).sum /
              (endCell - firstCell)
          val meanOverlap = meanOverCells(overlapSum)
          val id = s"turn-$chunkOffsetMs-$idx"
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
          failedEmbeddingRanges += ((beginMs, endMs))
        }
      }
    }
    (
      turns.toSeq,
      overlapFlags.toMap,
      overlapClasses.toMap,
      shortSegmentFlags.toMap,
      failedEmbeddingRanges.toSeq,
      segmentationFailureCount)
  }

  private def validateAsrToken(
      token: Option[String],
      kind: String,
      isKnown: String => Boolean): Option[String] =
    token.filter { t =>
      val known = isKnown(t)
      if (!known)
        logger.warn(
          s"asr$kind '$t' is not in the loaded ASR model's vocabulary; ignoring it and letting " +
            "the model use its default instead.")
      known
    }

  /** @return
    *   the transcript text, and `Some(message)` if transcription was attempted but failed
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
          val crop = cropToMaxSeconds(
            fullClipSamples.slice(startSample, endSample),
            options.maxAsrClipSeconds)
          val cropAnnotation = AnnotationAudio(AnnotatorType.AUDIO, crop, Map.empty)
          try {
            val result = model.generateFromAudio(
              batchAudio = Seq(cropAnnotation),
              batchSize = 1,
              maxOutputLength = options.asrMaxOutputLength,
              minOutputLength = options.asrMinOutputLength,
              doSample = options.asrDoSample,
              beamSize = options.asrBeamSize,
              numReturnSequences = options.asrNumReturnSequences,
              temperature = options.asrTemperature,
              topK = options.asrTopK,
              topP = options.asrTopP,
              repetitionPenalty = options.asrRepetitionPenalty,
              noRepeatNgramSize = options.asrNoRepeatNgramSize,
              randomSeed = options.asrRandomSeed,
              task = validateAsrToken(options.asrTask, "Task", model.tokenInVocabulary),
              language =
                validateAsrToken(options.asrLanguage, "Language", model.tokenInVocabulary),
              outputTimestamps = false)
            (result.headOption.flatMap(_.headOption).map(_.result.trim).getOrElse(""), None)
          } catch {
            case e: Exception =>
              val message = Option(e.getMessage).getOrElse(e.getClass.getSimpleName)
              logger.warn(s"Failed to transcribe a speaker turn, leaving it blank: $message")
              ("", Some(message))
          }
        }
    }
  }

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
              dominantSpeaker)
          else SegmentationFrame(1.0f - probs(0), 0.0f, Array(0.0f, 0.0f, 0.0f), dominantSpeaker)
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
    dominantSpeaker: Int)

private[ai] object SegmentationFrame {
  val Silence: Int = -1
  val Overlap: Int = -2
}

private[johnsnowlabs] object SpeakerDiarization {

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
  val overlapClassNames: Array[String] =
    Array("SPEAKERS_1_AND_2", "SPEAKERS_1_AND_3", "SPEAKERS_2_AND_3")
}
