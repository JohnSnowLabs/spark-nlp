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

/** One `SPEAKER`-type line of an RTTM file: a speaker's turn on a given recording. */
case class RTTMSegment(uri: String, tbegSeconds: Double, tdurSeconds: Double, speaker: String) {
  def tendSeconds: Double = tbegSeconds + tdurSeconds
}

/** Converts between Spark NLP's `SPEAKER`-typed `Annotation`s and RTTM (Rich Transcription Time
  * Marked), the standard NIST/DIHARD interchange format for diarization.
  *
  * Format (one line per turn):
  * {{{
  * SPEAKER <uri> <channel> <tbeg> <tdur> <NA> <NA> <speaker> <NA> <NA>
  * }}}
  */
object RTTMExporter {

  private val channel = "1"
  private val na = "<NA>"

  /** Renders `annotations` as RTTM text for recording `uri`, which must not contain whitespace.
    * `UNKNOWN` entries mark audio a model failed on, not a speaker, and are left out.
    */
  def toRTTM(annotations: Seq[Annotation], uri: String): String = {
    require(
      uri.nonEmpty && !uri.exists(_.isWhitespace),
      "uri must be non-empty with no whitespace: RTTM fields are space-separated, " +
        s"got '$uri'")
    annotations
      .filter(_.result != "UNKNOWN")
      .map { a =>
        val speaker = a.result
        val tbeg = a.begin / 1000.0
        val tdur = math.max(0.0, a.end - a.begin) / 1000.0
        // String.format with an explicit Locale, not the f"..." interpolator (which uses the
        // JVM's default Locale and would emit comma decimals on e.g. German/French hosts).
        String.format(
          java.util.Locale.US,
          "SPEAKER %s %s %.3f %.3f %s %s %s %s %s",
          uri,
          channel,
          Double.box(tbeg),
          Double.box(tdur),
          na,
          na,
          speaker,
          na,
          na)
      }
      .mkString("\n")
  }

  /** Parses RTTM text into segments, skipping non-`SPEAKER` lines. */
  def fromRTTM(text: String): Seq[RTTMSegment] = {
    text.linesIterator
      .map(_.trim)
      .filter(line => line.nonEmpty && !line.startsWith(";;"))
      .flatMap { line =>
        val fields = line.split("\\s+")
        if (fields.length >= 8 && fields(0) == "SPEAKER") {
          try {
            Some(
              RTTMSegment(
                uri = fields(1),
                tbegSeconds = fields(3).toDouble,
                tdurSeconds = fields(4).toDouble,
                speaker = fields(7)))
          } catch {
            case _: NumberFormatException => None
          }
        } else None
      }
      .toSeq
  }
}
