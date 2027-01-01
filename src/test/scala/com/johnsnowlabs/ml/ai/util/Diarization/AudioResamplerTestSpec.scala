package com.johnsnowlabs.ml.ai.util.Diarization

import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class AudioResamplerTestSpec extends AnyFlatSpec {

  private def tone(frequency: Double, rate: Int): Array[Float] =
    Array.tabulate(rate)(i => (0.5 * math.sin(2 * math.Pi * frequency * i / rate)).toFloat)

  private def rms(samples: Array[Float]): Double =
    math.sqrt(samples.map(v => v.toDouble * v).sum / samples.length)

  "AudioResampler" should "reproduce a tone at the new rate" taggedAs FastTest in {
    val expected = tone(440, 16000)
    Seq(8000, 22050, 44100, 48000).foreach { rate =>
      val out = AudioResampler.resample(tone(440, rate), rate, 16000)
      assert(out.length == 16000, rate)
      // the first and last samples lack neighbours on one side
      val error = (100 until 15900).map(i => math.abs(out(i) - expected(i))).max
      assert(error < 0.01, s"$rate Hz: max error $error")
    }
  }

  it should "remove what the new rate cannot represent instead of folding it back" taggedAs FastTest in {
    val out = AudioResampler.resample(tone(12000, 44100), 44100, 16000)
    assert(rms(out) < 0.01, rms(out))
  }

  it should "return the input when the rate does not change" taggedAs FastTest in {
    val samples = tone(440, 16000)
    assert(AudioResampler.resample(samples, 16000, 16000) eq samples)
    assert(AudioResampler.resample(Array.emptyFloatArray, 8000, 16000).isEmpty)
  }
}
