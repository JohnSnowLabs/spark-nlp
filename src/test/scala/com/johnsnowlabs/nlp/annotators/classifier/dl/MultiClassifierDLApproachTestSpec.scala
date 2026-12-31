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

package com.johnsnowlabs.nlp.annotators.classifier.dl

import com.johnsnowlabs.nlp.{Annotation, AnnotatorType, SparkAccessor}
import com.johnsnowlabs.tags.FastTest
import org.apache.spark.sql.functions.{col, split}
import org.apache.spark.sql.types.{ArrayType, MetadataBuilder, StringType}
import org.scalatest.flatspec.AnyFlatSpec

class MultiClassifierDLApproachTestSpec extends AnyFlatSpec {

  "MultiClassifierDLApproach" should "train on labels made with split, whose array type holds no nulls" taggedAs FastTest in {
    import SparkAccessor.spark.implicits._

    val embeddingsMetadata = new MetadataBuilder()
      .putString("annotatorType", AnnotatorType.SENTENCE_EMBEDDINGS)
      .putString("ref", "test")
      .build()
    def embeddings(value: Float) = Seq(
      Annotation(
        AnnotatorType.SENTENCE_EMBEDDINGS,
        0,
        0,
        "text",
        Map("sentence" -> "0"),
        Array.fill(4)(value)))
    val data = Seq((embeddings(1f), "good,short"), (embeddings(-1f), "bad"))
      .toDF("embeddings", "labels")
      .withColumn("embeddings", col("embeddings").as("embeddings", embeddingsMetadata))
      .withColumn("labels", split(col("labels"), ","))
    assert(data.schema("labels").dataType == ArrayType(StringType, containsNull = false))

    val model = new MultiClassifierDLApproach()
      .setInputCols("embeddings")
      .setOutputCol("category")
      .setLabelColumn("labels")
      .setMaxEpochs(1)
      .fit(data)

    assert(model.getClasses.toSet == Set("good", "short", "bad"))
  }
}
