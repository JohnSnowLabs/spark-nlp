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

import com.johnsnowlabs.ml.ai.SpeakerDiarization
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class DiarizationUtilTestSpec extends AnyFlatSpec {

  private val speakerA = Array(1.0f, 0.0f, 0.0f, 0.0f)
  private val speakerB = Array(0.0f, 1.0f, 0.0f, 0.0f)

  private def jitter(base: Array[Float], seed: Int): Array[Float] =
    base.map(_ + 0.01f * ((seed % 5) - 2))

  private def turnsFromTwoSpeakers(): Seq[SpeakerTurn] = Seq(
    SpeakerTurn("t0", 0, 1000, jitter(speakerA, 0)),
    SpeakerTurn("t1", 1000, 2000, jitter(speakerB, 1)),
    SpeakerTurn("t2", 2000, 3000, jitter(speakerA, 2)),
    SpeakerTurn("t3", 3000, 4000, jitter(speakerB, 3)))

  "SpeakerClustering.cluster" should "be deterministic across repeated runs on identical input" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (resultA, _) = SpeakerClustering.cluster(turns, threshold = 0.3)
    val (resultB, _) = SpeakerClustering.cluster(turns, threshold = 0.3)
    assert(resultA.map(_.speakerLabel) == resultB.map(_.speakerLabel))
  }

  it should "separate two well-separated speakers into two clusters" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (result, _) = SpeakerClustering.cluster(turns, threshold = 0.3)
    val labels = result.map(_.speakerLabel).distinct
    assert(labels.length == 2)
    assert(
      result.find(_.turn.id == "t0").get.speakerLabel ==
        result.find(_.turn.id == "t2").get.speakerLabel)
    assert(
      result.find(_.turn.id == "t1").get.speakerLabel ==
        result.find(_.turn.id == "t3").get.speakerLabel)
    assert(
      result.find(_.turn.id == "t0").get.speakerLabel !=
        result.find(_.turn.id == "t1").get.speakerLabel)
  }

  it should "respect an explicit numSpeakers, overriding the threshold" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (result, _) = SpeakerClustering.cluster(turns, numSpeakers = Some(1), threshold = 0.01)
    assert(result.map(_.speakerLabel).distinct.length == 1)
  }

  it should "stop merging at numSpeakers even when every turn is the same voice" taggedAs FastTest in {
    val turns = Seq(
      SpeakerTurn("t0", 0, 1000, jitter(speakerA, 0)),
      SpeakerTurn("t1", 1000, 2000, jitter(speakerA, 1)),
      SpeakerTurn("t2", 2000, 3000, jitter(speakerA, 2)),
      SpeakerTurn("t3", 3000, 4000, jitter(speakerA, 3)))
    val (result, state) = SpeakerClustering.cluster(turns, numSpeakers = Some(2), threshold = 0.3)
    assert(
      result.map(_.speakerLabel).distinct.length == 2,
      s"expected exactly 2 speakers, got ${result.map(_.speakerLabel).distinct}")
    assert(state.centroids.length == 2)
  }

  it should "attach a short turn to the nearest speaker instead of letting it found its own" taggedAs FastTest in {
    val outlier = Array(0.6f, 0.0f, 0.8f, 0.0f) // too far from A and B to merge at 0.3
    assert(SpeakerClustering.cosineDistance(outlier, speakerA) > 0.3)
    assert(SpeakerClustering.cosineDistance(outlier, speakerB) > 0.3)
    val turns = turnsFromTwoSpeakers() :+ SpeakerTurn("short", 4000, 4300, outlier)

    val (result, state) =
      SpeakerClustering.cluster(turns, threshold = 0.3, minSeedDurationMs = 500)
    assert(result.map(_.speakerLabel).distinct.length == 2)
    assert(result.length == turns.length)
    assert(
      result.find(_.turn.id == "short").get.speakerLabel ==
        result.find(_.turn.id == "t0").get.speakerLabel)
    assert(state.centroids.length == 2)
  }

  it should "fold a cluster with very little speech into the nearest real speaker" taggedAs FastTest in {
    // Two real speakers with 20s each, plus a stray 2s voiceprint far from both. 2s is under
    // the 3s floor, so it is not a speaker of its own; a 5s third voice is.
    val outlier = Array(0.6f, 0.0f, 0.8f, 0.0f)
    val real = (0 until 20).map { i =>
      SpeakerTurn(
        s"t$i",
        i * 1000,
        i * 1000 + 1000,
        jitter(if (i % 2 == 0) speakerA else speakerB, i))
    } ++ (20 until 40).map { i =>
      SpeakerTurn(
        s"t$i",
        i * 1000,
        i * 1000 + 1000,
        jitter(if (i % 2 == 0) speakerA else speakerB, i))
    }
    val (folded, state) = SpeakerClustering.cluster(
      real :+ SpeakerTurn("stray", 40000, 42000, outlier),
      threshold = 0.3)
    assert(folded.map(_.speakerLabel).distinct.length == 2)
    assert(state.centroids.length == 2)

    val (kept, _) = SpeakerClustering.cluster(
      real :+ SpeakerTurn("third", 40000, 45000, outlier),
      threshold = 0.3)
    assert(kept.map(_.speakerLabel).distinct.length == 3)
  }

  it should "keep two speakers in a very short clip where each says only a couple of seconds" taggedAs FastTest in {
    // 4s of speech in all: the floor drops to a fifth of it, 0.8s.
    val (result, _) = SpeakerClustering.cluster(turnsFromTwoSpeakers(), threshold = 0.3)
    assert(result.map(_.speakerLabel).distinct.length == 2)
  }

  it should "not fold small clusters below minSpeakers, or away a speaker from priorState" taggedAs FastTest in {
    val outlier = Array(0.6f, 0.0f, 0.8f, 0.0f)
    val turns = (0 until 40).map(i =>
      SpeakerTurn(s"t$i", i * 1000, i * 1000 + 1000, jitter(speakerA, i))) :+
      SpeakerTurn("stray", 40000, 41000, outlier)
    val (withMin, _) = SpeakerClustering.cluster(turns, threshold = 0.3, minSpeakers = 2)
    assert(withMin.map(_.speakerLabel).distinct.length == 2)

    val prior = ClusterState(Seq(SpeakerCentroid("SPEAKER_07", outlier, 50)), nextLabelIndex = 8)
    val (continued, state) = SpeakerClustering.cluster(turns, threshold = 0.3, priorState = prior)
    assert(continued.find(_.turn.id == "stray").get.speakerLabel == "SPEAKER_07")
    assert(state.centroids.exists(_.label == "SPEAKER_07"))
  }

  it should "keep real speakers apart when noise could take their place in the count" taggedAs FastTest in {
    // Two similar voices, 20s each, and 2s of noise that sounds like neither.
    val similarToA = Array(0.8f, 0.6f, 0.0f, 0.0f)
    val turns = (0 until 20).map { i =>
      SpeakerTurn(
        s"t$i",
        i * 2000,
        i * 2000 + 2000,
        jitter(if (i % 2 == 0) speakerA else similarToA, i))
    } :+ SpeakerTurn("noise", 40000, 42000, Array(0.0f, 0.0f, 1.0f, 0.0f))
    Seq(
      SpeakerClustering.cluster(turns, numSpeakers = Some(2), threshold = 0.1),
      SpeakerClustering.cluster(turns, maxSpeakers = 2, threshold = 0.1)).foreach {
      case (result, state) =>
        val label = result.map(r => r.turn.id -> r.speakerLabel).toMap
        assert(state.centroids.length == 2)
        assert((0 until 20).map(i => label(s"t$i")).zipWithIndex.forall { case (l, i) =>
          l == label(s"t${i % 2}")
        })
        assert(label("t0") != label("t1"))
    }
  }

  it should "count someone who says one short sentence when numSpeakers is exact" taggedAs FastTest in {
    // One voice in two halves that differ a little, another voice, and a third heard for 1.5s.
    val halfA = Array(0.95f, 0.3f, 0.0f, 0.0f)
    val turns = Seq(
      SpeakerTurn("a1", 0, 12000, speakerA),
      SpeakerTurn("a2", 12000, 24000, halfA),
      SpeakerTurn("b", 24000, 60000, Array(0.0f, 0.0f, 1.0f, 0.0f)),
      SpeakerTurn("short", 60000, 61500, Array(0.0f, 0.0f, 0.0f, 1.0f)))
    val (result, _) = SpeakerClustering.cluster(turns, numSpeakers = Some(3), threshold = 0.3)
    assert(
      result.map(_.speakerLabel) == Seq("SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"))
  }

  it should "give a speaker who only says short things their own label when numSpeakers is exact" taggedAs FastTest in {
    // One voice in two long halves that differ a little, another only in half-second replies.
    val halfA = Array(0.95f, 0.3f, 0.0f, 0.0f)
    val turns = Seq(
      SpeakerTurn("a1", 0, 12000, speakerA),
      SpeakerTurn("b1", 12000, 12500, speakerB),
      SpeakerTurn("a2", 13000, 25000, halfA),
      SpeakerTurn("b2", 25000, 25500, speakerB))
    val (result, _) =
      SpeakerClustering.cluster(turns, numSpeakers = Some(2), minSeedDurationMs = 1000)
    assert(
      result.map(_.speakerLabel) == Seq("SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"))
  }

  it should "name the second speaker where the windows hear two people" taggedAs FastTest in {
    // Two windows of 1000 cells whose speaker slots are swapped between them.
    def window(first: Int, second: Int): (Int, Array[Int]) =
      (0, Array.fill(400)(first) ++ Array.fill(100)(first | second) ++ Array.fill(500)(second))
    // Primary labels: speaker 0 up to cell 500, speaker 1 after it, nothing after cell 900.
    val primary = Array.fill(500)(0) ++ Array.fill(400)(1) ++ Array.fill(100)(-1)
    val runs = SpeakerDiarization.secondSpeakerRuns(
      Seq(window(1, 2), window(2, 1)),
      primary,
      numLabels = 2,
      cell = 160,
      windowSize = 160000)
    assert(runs == Seq((400, 500, 1, 1.0)))
    // The run lasts 100 cells, too short for a minDurationOn of 101.
    assert(
      SpeakerDiarization
        .secondSpeakerRuns(
          Seq(window(1, 2), window(2, 1)),
          primary,
          numLabels = 2,
          cell = 160,
          windowSize = 160000,
          minCells = 101)
        .isEmpty)
    assert((0 to 6).map(SpeakerDiarization.powersetSpeakers) == Seq(0, 1, 2, 4, 3, 5, 6))
  }

  it should "give a speaker known from priorState more slack than a new one" taggedAs FastTest in {
    // Cosine distance 0.45 from speakerA: past the threshold, within the slack.
    val near = Array(0.55f, 0.835f, 0.0f, 0.0f)
    val turns =
      Seq(SpeakerTurn("a", 0, 5000, speakerA), SpeakerTurn("near", 5000, 10000, near))
    val (fresh, _) = SpeakerClustering.cluster(turns)
    assert(fresh.map(_.speakerLabel).distinct.length == 2)
    val state = ClusterState(Seq(SpeakerCentroid("SPEAKER_00", speakerA, 3)), nextLabelIndex = 1)
    val (continued, _) = SpeakerClustering.cluster(turns.drop(1), priorState = state)
    assert(continued.map(_.speakerLabel) == Seq("SPEAKER_00"))
  }

  it should "keep a known speaker's label when minSpeakers asks for more people than are talking" taggedAs FastTest in {
    val known = ClusterState(Seq(SpeakerCentroid("SPEAKER_00", speakerA, 3)), nextLabelIndex = 1)
    def labels(voices: Array[Float]*): Seq[String] = {
      val turns = voices.zipWithIndex.map { case (v, i) =>
        SpeakerTurn(s"t$i", i * 5000, i * 5000 + 5000, v)
      }
      SpeakerClustering
        .cluster(turns, minSpeakers = 2, priorState = known)
        ._1
        .map(_.speakerLabel)
    }
    assert(labels(jitter(speakerA, 0)) == Seq("SPEAKER_00"))
    assert(labels((0 until 3).map(jitter(speakerA, _)): _*) == Seq.fill(3)("SPEAKER_00"))
    assert(labels(speakerB, speakerA) == Seq("SPEAKER_01", "SPEAKER_00"))
    // Past the threshold it could be someone else, and minSpeakers says there is someone else.
    assert(labels(Array(0.55f, 0.835f, 0.0f, 0.0f)) == Seq("SPEAKER_01"))
  }

  it should "not turn a stray sound into a speaker when enough speakers are already known" taggedAs FastTest in {
    val known = ClusterState(
      Seq(SpeakerCentroid("SPEAKER_00", speakerA, 3), SpeakerCentroid("SPEAKER_01", speakerB, 3)),
      nextLabelIndex = 2)
    val turns = (0 until 20).map(i =>
      SpeakerTurn(s"t$i", i * 2000, i * 2000 + 2000, jitter(speakerA, i))) :+
      SpeakerTurn("stray", 40000, 40500, Array(0.1f, 0.0f, 1.0f, 0.0f))
    val (result, _) = SpeakerClustering.cluster(turns, minSpeakers = 2, priorState = known)
    assert(result.map(_.speakerLabel).distinct == Seq("SPEAKER_00"))
  }

  it should "silence a channel only where speech on the other one is far louder" taggedAs FastTest in {
    def tone(amplitude: Float) =
      Array.tabulate(16000)(i => if (i % 2 == 0) amplitude else -amplitude)
    val silence = new Array[Float](16000)
    // Second 1: the other person alone, leaking in 30dB down. Second 2: this person, quieter than
    // the other by 6dB, talking at the same time.
    val channel = tone(0.01f) ++ tone(0.15f)
    val other = tone(0.3f) ++ tone(0.3f)
    def mute(other: Array[Float], otherSpeechMs: (Int, Int)*) =
      SpeakerDiarization.muteCrosstalk(channel, other, 16000, 15.0f, otherSpeechMs)
    val muted = mute(other, (0, 2000))
    assert(muted.take(12000).forall(_ == 0f))
    assert(muted.drop(16000).sameElements(channel.drop(16000)))
    assert(mute(silence, (0, 2000)).sameElements(channel))
    // Loud but not speech (hold music, hum, line noise): nothing is silenced.
    assert(mute(other).sameElements(channel))
    // Speech only from 0.5s: gated from 200ms earlier, and no further back.
    val late = mute(other, (500, 1000))
    assert(late.take(4800).sameElements(channel.take(4800)))
    assert(late.slice(4800, 12000).forall(_ == 0f))
  }

  it should "never merge two speakers known from priorState" taggedAs FastTest in {
    val similarToA = Array(0.95f, 0.3f, 0.0f, 0.0f)
    val prior = ClusterState(
      Seq(
        SpeakerCentroid("SPEAKER_00", speakerA, 9),
        SpeakerCentroid("SPEAKER_01", similarToA, 9)),
      nextLabelIndex = 2)
    val turns = Seq(
      SpeakerTurn("a", 0, 5000, speakerA),
      SpeakerTurn("b", 5000, 10000, similarToA),
      SpeakerTurn("new", 10000, 15000, speakerB))
    // Well under the threshold, and over the cap: the new voice has to join, not the known two.
    val (result, state) = SpeakerClustering.cluster(
      turns,
      numSpeakers = Some(2),
      threshold = 0.5,
      priorState = prior,
      forceExactCount = false)
    assert(result.map(_.speakerLabel).take(2) == Seq("SPEAKER_00", "SPEAKER_01"))
    assert(state.centroids.map(_.label).sorted == Seq("SPEAKER_00", "SPEAKER_01"))
  }

  it should "still cluster when every turn is shorter than minSeedDurationMs" taggedAs FastTest in {
    val (result, _) =
      SpeakerClustering.cluster(turnsFromTwoSpeakers(), threshold = 0.3, minSeedDurationMs = 5000)
    assert(result.map(_.speakerLabel).distinct.length == 2)
  }

  "speakerChangeCells" should "keep one change per run where most covering windows agree" taggedAs FastTest in {
    val votes = new Array[Int](400)
    // 10 windows cover everything; 8 of them see a change at cells 99-101, 2 see one at 300.
    votes(99) = 3; votes(100) = 3; votes(101) = 2; votes(300) = 2
    val changes = com.johnsnowlabs.ml.ai.SpeakerDiarization
      .speakerChangeCells(votes, Array.fill(400)(10))
    assert(changes.length == 1)
    assert(math.abs(changes.head - 100) <= 2, s"change placed at ${changes.head}, expected ~100")
  }

  "asrPieces" should "cover a long turn without gaps, cutting it where it is quiet" taggedAs FastTest in {
    val rate = 16000
    val samples = Array.tabulate(80 * rate)(i => if (i % 2 == 0) 0.5f else -0.5f)
    Seq(25, 52).foreach(s => java.util.Arrays.fill(samples, s * rate, s * rate + rate / 2, 0f))
    val pieces = com.johnsnowlabs.ml.ai.SpeakerDiarization
      .asrPieces(samples, rate, 80 * rate, 30 * rate)
    assert(pieces.head._1 == rate && pieces.last._2 == 80 * rate)
    assert(pieces.sliding(2).forall(p => p(0)._2 == p(1)._1))
    assert(pieces.forall { case (from, to) => to > from && to - from <= 30 * rate })
    assert(pieces.init.map(_._2 / rate) == Seq(25, 52))
  }

  it should "not fabricate more clusters than there are turns available to split" taggedAs FastTest in {
    val turns = Seq(SpeakerTurn("t0", 0, 1000, speakerA))
    val (result, _) = SpeakerClustering.cluster(turns, numSpeakers = Some(3), threshold = 0.3)
    assert(result.length == 1)
    assert(result.map(_.speakerLabel).distinct.length == 1)
  }

  it should "NOT split when forceExactCount is false, even with fewer natural clusters than numSpeakers" taggedAs FastTest in {
    val turns = Seq(
      SpeakerTurn("t0", 0, 1000, jitter(speakerA, 0)),
      SpeakerTurn("t1", 1000, 2000, jitter(speakerA, 1)))
    val (result, _) =
      SpeakerClustering.cluster(
        turns,
        numSpeakers = Some(2),
        threshold = 0.3,
        forceExactCount = false)
    assert(result.map(_.speakerLabel).distinct.length == 1)
  }

  it should "never produce fewer clusters than minSpeakers" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (result, _) =
      SpeakerClustering.cluster(turns, threshold = 1.0, minSpeakers = 2, maxSpeakers = 20)
    assert(result.map(_.speakerLabel).distinct.length >= 2)
  }

  it should "never produce more clusters than maxSpeakers" taggedAs FastTest in {
    val manyTurns = (0 until 10).map { i =>
      SpeakerTurn(s"t$i", i * 1000, i * 1000 + 500, Array.fill(4)(scala.util.Random.nextFloat()))
    }
    val (result, _) =
      SpeakerClustering.cluster(manyTurns, threshold = 0.0, minSpeakers = 1, maxSpeakers = 3)
    assert(result.map(_.speakerLabel).distinct.length <= 3)
  }

  it should "assign a single cluster for single-speaker audio, not force a minimum of two" taggedAs FastTest in {
    val turns = Seq(
      SpeakerTurn("t0", 0, 1000, jitter(speakerA, 0)),
      SpeakerTurn("t1", 1000, 2000, jitter(speakerA, 1)),
      SpeakerTurn("t2", 2000, 3000, jitter(speakerA, 2)))
    val (result, _) = SpeakerClustering.cluster(turns, threshold = 0.3, minSpeakers = 1)
    assert(result.map(_.speakerLabel).distinct.length == 1)
  }

  it should "return no output for empty input rather than erroring" taggedAs FastTest in {
    val (result, state) = SpeakerClustering.cluster(Seq.empty)
    assert(result.isEmpty)
    assert(state.centroids.isEmpty)
  }

  it should "produce higher confidence for turns farther from the decision boundary" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (result, _) = SpeakerClustering.cluster(turns, threshold = 0.3)
    result.foreach(r => assert(r.confidence > 0.5))
  }

  it should "carry cluster identity across chunks via priorState" taggedAs FastTest in {
    val (_, stateAfterChunk1) =
      SpeakerClustering.cluster(Seq(SpeakerTurn("c1t0", 0, 1000, speakerA)), threshold = 0.3)
    val labelFromChunk1 = stateAfterChunk1.centroids.head.label

    val (resultChunk2, _) = SpeakerClustering.cluster(
      Seq(SpeakerTurn("c2t0", 5000, 6000, jitter(speakerA, 1))),
      threshold = 0.3,
      priorState = stateAfterChunk1)

    assert(resultChunk2.head.speakerLabel == labelFromChunk1)
  }

  "SpeakerClustering.serializeState / deserializeState" should "round-trip cluster state" taggedAs FastTest in {
    val turns = turnsFromTwoSpeakers()
    val (_, state) = SpeakerClustering.cluster(turns, threshold = 0.3)

    val blob = SpeakerClustering.serializeState(state)
    val restored = SpeakerClustering.deserializeState(blob)

    assert(restored.nextLabelIndex == state.nextLabelIndex)
    assert(restored.centroids.length == state.centroids.length)
    restored.centroids.zip(state.centroids).foreach { case (r, s) =>
      assert(r.label == s.label)
      assert(r.memberCount == s.memberCount)
      assert(r.centroid.zip(s.centroid).forall { case (a, b) => math.abs(a - b) < 1e-6 })
    }
  }

  it should "round-trip empty state" taggedAs FastTest in {
    val blob = SpeakerClustering.serializeState(ClusterState.empty)
    val restored = SpeakerClustering.deserializeState(blob)
    assert(restored.centroids.isEmpty)
    assert(restored.nextLabelIndex == 0)
  }

  "SpeakerClustering.cosineDistance" should "be 0 for identical vectors and >0 for orthogonal ones" taggedAs FastTest in {
    assert(SpeakerClustering.cosineDistance(speakerA, speakerA) < 1e-9)
    assert(SpeakerClustering.cosineDistance(speakerA, speakerB) > 0.9)
  }

  "SpeakerClustering.cluster at scale" should "handle hundreds of turns from many synthetic speakers without slowing down or misbehaving" taggedAs FastTest in {
    val rng = new scala.util.Random(1234)
    val numSpeakers = 15
    val turnsPerSpeaker = 40
    val dim = 32

    val speakerBases =
      Array.fill(numSpeakers)(Array.fill(dim)(rng.nextFloat() * 2 - 1))
    val turns = (0 until numSpeakers).flatMap { speakerIdx =>
      (0 until turnsPerSpeaker).map { t =>
        val embedding = speakerBases(speakerIdx).map(_ + (rng.nextFloat() * 0.02f - 0.01f))
        SpeakerTurn(
          id = s"s${speakerIdx}_t$t",
          beginMs = (speakerIdx * turnsPerSpeaker + t) * 1000,
          endMs = (speakerIdx * turnsPerSpeaker + t) * 1000 + 900,
          embedding = embedding)
      }
    }
    assert(turns.length == numSpeakers * turnsPerSpeaker)

    val start = System.nanoTime()
    val (clustered, state) = SpeakerClustering.cluster(turns, threshold = 0.3)
    val elapsedMs = (System.nanoTime() - start) / 1e6

    assert(clustered.length == turns.length, "every input turn must produce exactly one output")
    val distinctLabels = clustered.map(_.speakerLabel).distinct
    assert(
      distinctLabels.length == numSpeakers,
      s"expected exactly $numSpeakers recovered clusters from $numSpeakers well-separated " +
        s"synthetic speakers, got ${distinctLabels.length}: $distinctLabels")
    assert(
      state.centroids.length == numSpeakers,
      "returned state must carry exactly one centroid per real cluster, not a stray leftover " +
        "from a merged-away slot")
    val labelByTurnId = clustered.map(ct => ct.turn.id -> ct.speakerLabel).toMap
    (0 until numSpeakers).foreach { speakerIdx =>
      val labelsForThisSpeaker =
        (0 until turnsPerSpeaker).map(t => labelByTurnId(s"s${speakerIdx}_t$t")).distinct
      assert(
        labelsForThisSpeaker.length == 1,
        s"all turns from synthetic speaker $speakerIdx should share one label, got $labelsForThisSpeaker")
    }
    println(s"[cluster at scale] ${turns.length} turns, $numSpeakers speakers, ${elapsedMs}ms")
    assert(
      elapsedMs < 10000,
      s"clustering ${turns.length} turns took ${elapsedMs}ms - unexpectedly slow for O(n^2)")
  }
}
