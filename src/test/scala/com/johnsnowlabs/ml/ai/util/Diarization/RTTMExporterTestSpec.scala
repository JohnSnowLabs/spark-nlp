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

import com.johnsnowlabs.nlp.Annotation
import com.johnsnowlabs.nlp.AnnotatorType.SPEAKER
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

import java.util.Locale

class RTTMExporterTestSpec extends AnyFlatSpec {

  private val turns = Seq(
    Annotation(SPEAKER, 0, 6286, "SPEAKER_00", Map("confidence" -> "0.9644")),
    Annotation(SPEAKER, 7335, 11354, "SPEAKER_01", Map("confidence" -> "0.9684")))

  "toRTTM" should "read the speaker label from result, not from metadata" taggedAs FastTest in {
    val rttm = RTTMExporter.toRTTM(turns, "demo_call")
    assert(
      !rttm.contains("UNKNOWN"),
      s"speaker label must come from Annotation.result, not the no-longer-populated " +
        s"metadata('speaker') key: $rttm")
    assert(rttm.contains("SPEAKER_00"))
    assert(rttm.contains("SPEAKER_01"))
  }

  it should "format one SPEAKER line per turn with begin/dur in seconds" taggedAs FastTest in {
    val rttm = RTTMExporter.toRTTM(turns, "demo_call")
    val lines = rttm.linesIterator.toSeq
    assert(lines.length == 2)
    assert(lines.head == "SPEAKER demo_call 1 0.000 6.286 <NA> <NA> SPEAKER_00 <NA> <NA>")
  }

  it should "leave out audio a model failed on" taggedAs FastTest in {
    val failed = Annotation(SPEAKER, 6286, 7335, "UNKNOWN", Map("error" -> "embedding_failed"))
    assert(
      RTTMExporter.toRTTM(turns :+ failed, "demo_call") == RTTMExporter
        .toRTTM(turns, "demo_call"))
  }

  it should "reject a recording ID that would break the space-separated format" taggedAs FastTest in {
    Seq("", "demo call", "demo\tcall").foreach { uri =>
      assertThrows[IllegalArgumentException](RTTMExporter.toRTTM(turns, uri))
    }
  }

  "fromRTTM" should "round-trip what toRTTM produces" taggedAs FastTest in {
    val rttm = RTTMExporter.toRTTM(turns, "demo_call")
    val parsed = RTTMExporter.fromRTTM(rttm)
    assert(parsed.length == 2)
    assert(parsed.map(_.speaker) == Seq("SPEAKER_00", "SPEAKER_01"))
    assert(parsed.head.uri == "demo_call")
    assert(parsed.head.tbegSeconds == 0.0)
    assert(parsed.head.tendSeconds == 6.286)
  }

  it should "use period decimals under a comma-decimal default locale, and still round-trip" taggedAs FastTest in {
    val original = Locale.getDefault
    try {
      Locale.setDefault(Locale.GERMANY)
      val rttm = RTTMExporter.toRTTM(turns, "demo_call")
      assert(
        !rttm.contains(","),
        s"RTTM timestamps must use period decimals regardless of the JVM's default locale, " +
          s"got: $rttm")
      assert(rttm.contains("0.000") && rttm.contains("6.286"))

      val parsed = RTTMExporter.fromRTTM(rttm)
      assert(parsed.length == 2)
      assert(parsed.head.tendSeconds == 6.286)
    } finally Locale.setDefault(original)
  }

  it should "skip non-SPEAKER lines and lines that fail to parse" taggedAs FastTest in {
    val text =
      """;; comment
        |SPEAKER demo_call 1 0.000 6.286 <NA> <NA> SPEAKER_00 <NA> <NA>
        |SPKR-INFO demo_call 1 <NA> <NA> <NA> unknown <NA> <NA>
        |SPEAKER demo_call 1 not_a_number 6.286 <NA> <NA> SPEAKER_00 <NA> <NA>
        |""".stripMargin
    val parsed = RTTMExporter.fromRTTM(text)
    assert(parsed.length == 1)
    assert(parsed.head.speaker == "SPEAKER_00")
  }
}
