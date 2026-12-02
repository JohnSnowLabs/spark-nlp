/*
 * Copyright 2017-2026 John Snow Labs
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
package com.johnsnowlabs.reader.util

/** Explains the NoSuchMethodError Apache POI throws when Spark puts an older commons-io or
  * commons-compress ahead of the ones POI needs (SPARKNLP-1460). The fat jar shades both, so this
  * only fires for the thin Maven jar (spark.jars.packages).
  */
object PoiClasspath {

  /** Matches such an error and returns a message naming the conflict and the workaround. */
  def unapply(t: Throwable): Option[String] = t match {
    case e: NoSuchMethodError
        if Option(e.getMessage).exists(m =>
          m.contains("org.apache.commons.io.") || m.contains("org.apache.commons.compress.")) =>
      Some(
        "Apache POI needs commons-io 2.16+ and commons-compress 1.27+, but an older copy was " +
          "loaded first. Spark 3.3.x, 3.4.x, 3.5.0 and 3.5.1 ship commons-io 2.11.0 or 2.13.0, " +
          "and Spark 3.3.x to 3.5.x ship commons-compress 1.21 to 1.23.0. " +
          s"Missing method: ${e.getMessage}. Use the Spark NLP fat jar, or see " +
          "https://sparknlp.org/docs/en/unstructured_data_extraction for the --packages " +
          "workaround.")
    case _ => None
  }
}
