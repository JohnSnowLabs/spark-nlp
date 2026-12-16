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

/** Band-limited (Hann-windowed sinc) sample rate conversion for mono audio. */
object AudioResampler {

  /** Sinc zero crossings on each side of the output position. */
  private val zeroCrossings = 16

  private def gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)

  def resample(samples: Array[Float], fromRate: Int, toRate: Int): Array[Float] = {
    require(fromRate > 0 && toRate > 0, s"Sampling rates must be positive: $fromRate, $toRate")
    if (fromRate == toRate || samples.isEmpty) return samples

    // Output sample i sits at input position i * step / phases, so only `phases` distinct
    // fractional offsets exist and their filter weights are computed once.
    val divisor = gcd(fromRate, toRate)
    val phases = toRate / divisor
    val step = fromRate / divisor
    // When downsampling, the filter also removes what the lower rate cannot represent.
    val cutoff = math.min(1.0, toRate.toDouble / fromRate) * 0.945
    val halfWidth = zeroCrossings / cutoff
    val reach = math.ceil(halfWidth).toInt
    val weights = Array.tabulate(phases) { phase =>
      val offset = phase.toDouble / phases
      Array.tabulate(2 * reach + 1) { k =>
        val x = offset - (k - reach)
        if (math.abs(x) >= halfWidth) 0.0
        else {
          val arg = math.Pi * cutoff * x
          val sinc = if (arg == 0.0) 1.0 else math.sin(arg) / arg
          cutoff * sinc * (0.5 + 0.5 * math.cos(math.Pi * x / halfWidth))
        }
      }
    }

    val length = math.round(samples.length.toDouble * toRate / fromRate).toInt
    val output = new Array[Float](length)
    var i = 0
    while (i < length) {
      val position = i.toLong * step
      val base = (position / phases).toInt
      val filter = weights((position % phases).toInt)
      var sum = 0.0
      var k = 0
      while (k < filter.length) {
        val j = base + k - reach
        if (j >= 0 && j < samples.length) sum += samples(j) * filter(k)
        k += 1
      }
      output(i) = sum.toFloat
      i += 1
    }
    output
  }
}
