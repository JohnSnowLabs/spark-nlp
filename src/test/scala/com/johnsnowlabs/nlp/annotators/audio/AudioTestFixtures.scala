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

import com.johnsnowlabs.nlp.Annotation

import scala.io.Source

/** Reads a whitespace/newline-separated file of raw audio samples into a float array. Shared by
  * every audio test spec that reads such files.
  */
trait AudioTestFixtures {
  protected def loadFloats(path: String): Array[Float] = {
    val src = Source.fromFile(path)
    try {
      src.getLines().map(_.trim.toFloat).toArray
    } finally src.close()
  }
}

/** Adds the on-disk test-model scratch directory shared by the SpeakerDiarizer and WhisperForCTC
  * specs that load pretrained models from local disk instead of the model hub.
  */
trait ScratchAudioTestFixtures extends AudioTestFixtures {
  protected lazy val scratch: String = sys.env("SPARKNLP_SPEAKER_DIARIZER_TEST_SCRATCH")
  protected lazy val td: String = s"$scratch/models/testdata"

  protected def audio(name: String): Array[Float] = loadFloats(s"$td/${name}_floats.txt")
  protected def text(anns: Seq[Annotation]): String = anns.map(_.result).mkString(" ")
}
