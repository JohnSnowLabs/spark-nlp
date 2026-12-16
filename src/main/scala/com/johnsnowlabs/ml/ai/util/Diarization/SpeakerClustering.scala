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

package com.johnsnowlabs.ml.ai.util.Diarization

import com.johnsnowlabs.util.JsonParser
import org.json4s.Formats
import org.json4s.jackson.Serialization

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** One detected, embedded speech turn awaiting a speaker label. */
case class SpeakerTurn(id: String, beginMs: Int, endMs: Int, embedding: Array[Float])

/** A turn after clustering: which speaker it was assigned to, and how confidently. */
case class ClusteredTurn(turn: SpeakerTurn, speakerLabel: String, confidence: Double)

/** One cluster's running centroid, carried across chunks/streaming calls.
  *
  * @param label
  *   the speaker label this centroid currently represents
  * @param centroid
  *   running mean embedding of every turn merged into this cluster so far
  * @param memberCount
  *   number of turns merged into this cluster so far
  */
case class SpeakerCentroid(label: String, centroid: Array[Float], memberCount: Int)

/** Cluster state that can be threaded across `cluster` calls for the same session. */
case class ClusterState(centroids: Seq[SpeakerCentroid], nextLabelIndex: Int)

object ClusterState {
  val empty: ClusterState = ClusterState(Seq.empty, nextLabelIndex = 0)
}

/** Deterministic, dependency-free speaker clustering over turn embeddings: agglomerative
  * clustering with centroid linkage (cluster distance = cosine distance between the clusters'
  * member-weighted mean embeddings).
  */
object SpeakerClustering {

  /** A speaker needs at least this much speech (a fifth of all speech in very short clips), or
    * [[MinSpeakerSpeechShare]] of the recording's speech if that is more; smaller clusters are
    * folded into the nearest speaker. Picked with the 0.4 threshold on 40 VoxConverse recordings
    * and 2 AMI meetings. On 40 other recordings DER went from 14.0 to 13.3, and on 4 other
    * meetings from 21.1 to 18.9 with all 4 speaker counts right. The cost: someone with under 2%
    * of a long recording's speech can be folded into another speaker.
    */
  private[Diarization] val MinSpeakerSpeechMs = 3000
  private[Diarization] val MinSpeakerSpeechShare = 0.02

  /** How much further than `threshold` a turn may be from a speaker the caller already knows and
    * still join them. A short piece of a session gives noisy voiceprints, and without this the
    * 0.4 threshold invented new speakers when a recording was fed in pieces.
    */
  private[Diarization] val KnownSpeakerSlack = 0.1

  // A `def`, not a `val`: JsonParser.formats is a shared mutable var another component can
  // reassign at any time (e.g. on every .pretrained() call, see ResourceMetadata.parseJson), so
  // capturing it once here would let serializeState silently drift from what deserializeState
  // (which reads the live var via JsonParser.parseObject) actually uses.
  private implicit def formats: Formats = JsonParser.formats

  /** 1 - cosine similarity. */
  def cosineDistance(a: Array[Float], b: Array[Float]): Double = {
    require(a.length == b.length, "Embeddings must have the same dimensionality")
    var dot = 0.0
    var normA = 0.0
    var normB = 0.0
    var i = 0
    while (i < a.length) {
      dot += a(i).toDouble * b(i).toDouble
      normA += a(i).toDouble * a(i).toDouble
      normB += b(i).toDouble * b(i).toDouble
      i += 1
    }
    val denom = math.sqrt(normA) * math.sqrt(normB)
    if (denom == 0.0) 1.0 else 1.0 - (dot / denom)
  }

  private def weightedAverage(
      a: Array[Float],
      weightA: Int,
      b: Array[Float],
      weightB: Int): Array[Float] = {
    val totalWeight = (weightA + weightB).toDouble
    Array.tabulate(a.length) { i =>
      ((a(i).toDouble * weightA + b(i).toDouble * weightB) / totalWeight).toFloat
    }
  }

  /** Clusters `turns` into speakers, optionally continuing from `priorState`.
    *
    * @param turns
    *   turns to cluster, each already embedded
    * @param numSpeakers
    *   if set, the speaker count to end up with (see `forceExactCount`)
    * @param minSpeakers
    *   never merge below this many clusters. A voice that clearly matches a speaker from
    *   `priorState` still joins them: one person must not get a second label to make up the count
    * @param maxSpeakers
    *   merge down to this many clusters, however far apart they are. Speakers from `priorState`
    *   are never merged with each other, so a continued session can hold more
    * @param threshold
    *   cosine-distance cutoff for merging
    * @param priorState
    *   cluster centroids carried in from a previous chunk/call
    * @param forceExactCount
    *   whether `numSpeakers` is an exact target (merge down to it regardless of `threshold`) or
    *   only a cap on top of normal threshold-based merging
    * @param minSeedDurationMs
    *   turns shorter than this don't take part in clustering, since their embeddings are too
    *   noisy to found a speaker of their own; each is attached to the nearest resulting speaker
    *   afterwards. Ignored if every turn is that short.
    * @return
    *   each input turn labeled with a speaker and a confidence, plus the resulting state. The
    *   confidence is a sigmoid over the margin between a turn's distance to its own cluster and
    *   to the nearest other cluster: a relative separation score, not a calibrated probability.
    *   It is `1.0` whenever only one cluster survives, since there is nothing to separate from.
    */
  def cluster(
      turns: Seq[SpeakerTurn],
      numSpeakers: Option[Int] = None,
      minSpeakers: Int = 1,
      maxSpeakers: Int = 20,
      threshold: Double = 0.4,
      priorState: ClusterState = ClusterState.empty,
      forceExactCount: Boolean = true,
      minSeedDurationMs: Int = 0): (Seq[ClusteredTurn], ClusterState) = {

    if (turns.isEmpty) return (Seq.empty, priorState)

    case class WorkingCluster(
        var label: String,
        var centroid: Array[Float],
        var memberCount: Int,
        var turnIndices: ArrayBuffer[Int],
        var speechMs: Long = 0L)

    def durationMs(idx: Int): Long = (turns(idx).endMs - turns(idx).beginMs).toLong

    val clusters = new ArrayBuffer[WorkingCluster]()
    var nextLabelIndex = priorState.nextLabelIndex

    priorState.centroids.foreach { c =>
      clusters += WorkingCluster(c.label, c.centroid, c.memberCount, ArrayBuffer.empty)
    }
    val (seedIndices, shortIndices) = {
      val (seeds, short) =
        turns.indices.partition(i => turns(i).endMs - turns(i).beginMs >= minSeedDurationMs)
      if (seeds.isEmpty) (short, Seq.empty)
      else
        numSpeakers match {
          // An exact count needs a seed for every voice, and someone who only gives short replies
          // has none. So when the long turns hold fewer voices than asked for, the short turns
          // unlike all of them join in.
          case Some(target)
              if forceExactCount && short.nonEmpty &&
                cluster(seeds.map(turns), threshold = threshold)._2.centroids.length < target =>
            val (others, same) = short.partition(i =>
              seeds.forall(s =>
                cosineDistance(turns(i).embedding, turns(s).embedding) > threshold))
            ((seeds ++ others).sorted, same)
          case _ => (seeds, short)
        }
    }
    seedIndices.foreach { idx =>
      clusters += WorkingCluster(
        label = null,
        centroid = turns(idx).embedding,
        memberCount = 1,
        turnIndices = ArrayBuffer(idx),
        speechMs = durationMs(idx))
    }

    val distanceCache = Array.ofDim[Double](clusters.length, clusters.length)
    for (i <- clusters.indices; j <- (i + 1) until clusters.length) {
      val d = cosineDistance(clusters(i).centroid, clusters(j).centroid)
      distanceCache(i)(j) = d
      distanceCache(j)(i) = d
    }
    val alive = ArrayBuffer.fill(clusters.length)(true)

    // Min-heap instead of a full rescan per merge - a merge only changes the merged cluster's
    // distances, so only those get re-pushed. Same tie-break as a full scan; stale entries are
    // discarded lazily on pop.
    case class PairCandidate(i: Int, j: Int, d: Double)
    val pairOrdering: Ordering[PairCandidate] = Ordering.fromLessThan[PairCandidate] { (x, y) =>
      if (x.d != y.d) x.d < y.d
      else if (x.i != y.i) x.i < y.i
      else x.j < y.j
    }
    val pairHeap = new mutable.PriorityQueue[PairCandidate]()(pairOrdering.reverse)
    def enqueuePair(x: Int, y: Int): Unit = {
      val (lo, hi) = if (x < y) (x, y) else (y, x)
      pairHeap.enqueue(PairCandidate(lo, hi, distanceCache(lo)(hi)))
    }
    for (i <- clusters.indices; j <- (i + 1) until clusters.length) enqueuePair(i, j)

    def aliveCount: Int = alive.count(identity)

    // A cluster holding very little speech is almost always a few noisy voiceprints that never
    // got close enough to anyone, not a person: on 25-30 min meetings these took the count from
    // 4 to the maxSpeakers cap of 20. The 3s floor is capped at a fifth of the speech, so a short
    // clip where two people each say a couple of words still has two speakers.
    val totalSpeechMs = turns.indices.map(durationMs).sum
    val minClusterMs = math.max(
      math.min(MinSpeakerSpeechMs.toDouble, totalSpeechMs / 5.0),
      MinSpeakerSpeechShare * totalSpeechMs)
    def isSpeaker(c: WorkingCluster): Boolean = c.label != null || c.speechMs >= minClusterMs

    val (minCount, maxCount) = numSpeakers match {
      // Merges only, never splits: with fewer turns than the target, fewer speakers come out.
      case Some(target) if forceExactCount => (math.max(1, target), math.max(1, target))
      case Some(target) => (1, math.max(1, target))
      case None => (math.max(1, minSpeakers), math.max(1, maxSpeakers))
    }

    /** The closest pair that may be merged. Two speakers known from priorState never are: the
      * caller already has turns under both labels.
      */
    def closestPair(): Option[PairCandidate] = {
      while (pairHeap.nonEmpty) {
        val top = pairHeap.head
        val (a, b) = (clusters(top.i), clusters(top.j))
        if (!alive(top.i) || !alive(top.j) || distanceCache(top.i)(top.j) != top.d ||
          (a.label != null && b.label != null)) pairHeap.dequeue()
        else return Some(top)
      }
      None
    }

    def merge(i: Int, j: Int): Unit = {
      val a = clusters(i)
      val b = clusters(j)
      a.centroid = weightedAverage(a.centroid, a.memberCount, b.centroid, b.memberCount)
      a.memberCount += b.memberCount
      a.turnIndices ++= b.turnIndices
      a.speechMs += b.speechMs
      if (a.label == null) a.label = b.label
      alive(j) = false
      clusters.indices.filter(k => alive(k) && k != i).foreach { k =>
        val d = cosineDistance(a.centroid, clusters(k).centroid)
        distanceCache(i)(k) = d
        distanceCache(k)(i) = d
        enqueuePair(i, k)
      }
    }

    @scala.annotation.tailrec
    def mergeWhile(allowed: PairCandidate => Boolean): Unit = closestPair() match {
      case Some(pair) if allowed(pair) =>
        merge(pair.i, pair.j)
        mergeWhile(allowed)
      case _ =>
    }

    mergeWhile(pair => pair.d <= threshold && aliveCount > minCount)

    // New voices still close to a known speaker are that speaker. Within the threshold that goes
    // before minCount, or the count would be made up by giving the same person a second label.
    val (known, unknown) = clusters.indices.filter(alive).partition(clusters(_).label != null)
    if (known.nonEmpty) unknown.foreach { j =>
      val i = known.minBy(distanceCache(_)(j))
      val limit = if (aliveCount > minCount) threshold + KnownSpeakerSlack else threshold
      if (distanceCache(i)(j) <= limit) merge(i, j)
    }

    // Fold the noise clusters into the nearest real speaker before forcing the count down, or
    // the forced merges would join two real people to make room for them. Speakers from
    // priorState are kept, and so are the biggest minCount clusters: with an exact count, someone
    // who says one short sentence is still one of the speakers.
    val bySpeech = clusters.indices
      .filter(alive)
      .sortBy(k => (clusters(k).label == null, -clusters(k).speechMs))
    val (kept, dissolved) = bySpeech.zipWithIndex.partition { case (k, rank) =>
      rank < minCount || isSpeaker(clusters(k))
    }
    val keptClusters = kept.map { case (k, _) => clusters(k) }
    dissolved.foreach { case (k, _) =>
      alive(k) = false
      clusters(k).turnIndices.foreach { idx =>
        val nearest = keptClusters.minBy(c => cosineDistance(turns(idx).embedding, c.centroid))
        nearest.turnIndices += idx
      }
    }

    mergeWhile(_ => aliveCount > maxCount)

    val survivingClusters = clusters.indices.filter(alive).map(clusters)

    shortIndices.foreach { idx =>
      survivingClusters
        .minBy(c => cosineDistance(turns(idx).embedding, c.centroid))
        .turnIndices += idx
    }

    val withEarliestBegin = survivingClusters.zipWithIndex.map { case (c, idx) =>
      val earliestBegin =
        if (c.turnIndices.nonEmpty) c.turnIndices.map(turns(_).beginMs).min else Int.MaxValue
      (c, idx, earliestBegin)
    }
    withEarliestBegin.sortBy(t => (t._3, t._2)).foreach { case (c, _, _) =>
      if (c.label == null) {
        c.label = f"SPEAKER_$nextLabelIndex%02d"
        nextLabelIndex += 1
      }
    }

    def confidenceFor(turnIdx: Int, ownCluster: WorkingCluster): Double = {
      val embedding = turns(turnIdx).embedding
      val distOwn = cosineDistance(embedding, ownCluster.centroid)
      val others = survivingClusters.filter(_ ne ownCluster)
      if (others.isEmpty) 1.0
      else {
        val distNearestOther = others.map(o => cosineDistance(embedding, o.centroid)).min
        val margin = distNearestOther - distOwn
        1.0 / (1.0 + math.exp(-margin * 4.0))
      }
    }

    val results = new ArrayBuffer[ClusteredTurn]()
    survivingClusters.foreach { c =>
      c.turnIndices.foreach { idx =>
        results += ClusteredTurn(turns(idx), c.label, confidenceFor(idx, c))
      }
    }

    val resultState = ClusterState(
      centroids =
        survivingClusters.map(c => SpeakerCentroid(c.label, c.centroid, c.memberCount)).toSeq,
      nextLabelIndex = nextLabelIndex)

    val orderById = turns.zipWithIndex.map { case (t, i) => t.id -> i }.toMap
    (results.sortBy(r => orderById(r.turn.id)).toSeq, resultState)
  }

  /** Serializes cluster state to a JSON blob. */
  def serializeState(state: ClusterState): String = Serialization.write(state)

  /** Inverse of `serializeState`. */
  def deserializeState(blob: String): ClusterState = JsonParser.parseObject[ClusterState](blob)
}
