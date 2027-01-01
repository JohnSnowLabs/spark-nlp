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

package com.johnsnowlabs.nlp.annotators.audio.feature_extractor

import com.johnsnowlabs.nlp.annotators.audio.AudioTestFixtures
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

import scala.io.Source

class KaldiFbankTestSpec extends AnyFlatSpec with AudioTestFixtures {

  private def loadMatrix(path: String): Array[Array[Float]] =
    Source
      .fromFile(path)
      .getLines()
      .map(_.split(",").map(_.trim.toFloat))
      .toArray

  "KaldiFbank" should "match torchaudio.compliance.kaldi.fbank within tolerance" taggedAs FastTest in {
    val signal = loadFloats("src/test/resources/audio/csv/fbank_test_signal.csv")
    val reference = loadMatrix("src/test/resources/audio/csv/fbank_reference_torchaudio.csv")

    val fbank = new KaldiFbank(sampleFrequency = 16000, numMelBins = 80)
    assertClose(fbank.extractFeatures(signal), reference)
  }

  private def assertClose(
      actual: Array[Array[Float]],
      reference: Array[Array[Float]],
      meanTolerance: Double = 0.05,
      maxTolerance: Double = 0.5): Unit = {
    assert(
      actual.length == reference.length,
      s"frame count mismatch: got ${actual.length}, expected ${reference.length}")
    assert(actual.head.length == reference.head.length)

    var maxAbsDiff = 0.0
    var sumAbsDiff = 0.0
    var count = 0
    for (i <- actual.indices; j <- actual(i).indices) {
      val diff = math.abs(actual(i)(j) - reference(i)(j))
      maxAbsDiff = math.max(maxAbsDiff, diff)
      sumAbsDiff += diff
      count += 1
    }
    val meanAbsDiff = sumAbsDiff / count

    assert(meanAbsDiff < meanTolerance, s"mean abs diff too high: $meanAbsDiff")
    assert(maxAbsDiff < maxTolerance, s"max abs diff too high: $maxAbsDiff")
  }

  it should "drop a trailing partial frame rather than pad it (snip_edges=true)" taggedAs FastTest in {
    val fbank = new KaldiFbank(sampleFrequency = 16000, numMelBins = 80)
    val samples = Array.fill(400 + 50)(0.01f)
    val features = fbank.extractFeatures(samples)
    assert(features.length == 1)
  }

  it should "return empty output for audio shorter than one frame" taggedAs FastTest in {
    val fbank = new KaldiFbank(sampleFrequency = 16000, numMelBins = 80)
    assert(fbank.extractFeatures(Array.fill(100)(0.01f)).isEmpty)
  }

  "KaldiFbank.extractNormalizedFeatures" should "match what WeSpeaker feeds its ResNet models" taggedAs FastTest in {
    // torchaudio.compliance.kaldi.fbank(signal * 32768, num_mel_bins=80, window_type="hamming",
    // dither=0.0), minus its mean over time
    assertClose(
      KaldiFbank.extractNormalizedFeatures(
        loadFloats("src/test/resources/audio/csv/fbank_test_signal.csv")),
      loadMatrix("src/test/resources/audio/csv/fbank_reference_wespeaker.csv"),
      // Tighter than the test above: Kaldi's default window already comes within 0.05.
      meanTolerance = 0.001,
      maxTolerance = 0.02)
  }

  it should "zero-mean each dimension across time" taggedAs FastTest in {
    val signal = loadFloats("src/test/resources/audio/csv/fbank_test_signal.csv")
    val normalized = KaldiFbank.extractNormalizedFeatures(signal)
    val dim = normalized.head.length
    for (d <- 0 until dim) {
      val mean = normalized.map(_(d)).sum / normalized.length
      assert(math.abs(mean) < 1e-3, s"dimension $d mean not ~0: $mean")
    }
  }
}
