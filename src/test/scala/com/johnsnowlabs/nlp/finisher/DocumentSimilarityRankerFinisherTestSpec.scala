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

package com.johnsnowlabs.nlp.finisher

import com.johnsnowlabs.nlp.{Annotation, AnnotatorType, SparkAccessor}
import com.johnsnowlabs.tags.FastTest
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types.MetadataBuilder
import org.scalatest.flatspec.AnyFlatSpec

class DocumentSimilarityRankerFinisherTestSpec extends AnyFlatSpec {

  "DocumentSimilarityRankerFinisher" should "leave out documents without neighbors" taggedAs FastTest in {
    import SparkAccessor.spark.implicits._

    def ranking(id: String, neighbors: String) = Seq(
      Annotation(
        AnnotatorType.DOC_SIMILARITY_RANKINGS,
        0,
        0,
        "text",
        Map("lshId" -> id, "lshNeighbors" -> neighbors)))
    val rankings = Seq(ranking("1", "[(2,0.5),(3,0.7)]"), ranking("4", "[]"))
      .toDF("doc_similarity_rankings")
      .withColumn(
        "doc_similarity_rankings",
        col("doc_similarity_rankings").as(
          "doc_similarity_rankings",
          new MetadataBuilder()
            .putString("annotatorType", AnnotatorType.DOC_SIMILARITY_RANKINGS)
            .build()))

    val finished = new DocumentSimilarityRankerFinisher()
      .setInputCols("doc_similarity_rankings")
      .setExtractNearestNeighbor(true)
      .transform(rankings)
      .select("nearest_neighbor_id", "nearest_neighbor_distance")
      .as[(Int, String)]
      .collect()

    assert(finished.toSeq == Seq((2, "0.5")))
  }
}
