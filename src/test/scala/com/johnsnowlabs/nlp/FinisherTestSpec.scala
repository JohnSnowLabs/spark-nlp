/*
 * Copyright 2017-2022 John Snow Labs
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

package com.johnsnowlabs.nlp

import com.johnsnowlabs.nlp.annotators.Tokenizer
import com.johnsnowlabs.nlp.embeddings.WordEmbeddings
import com.johnsnowlabs.tags.FastTest
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.StopWordsRemover
import org.apache.spark.sql.Row
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types.MetadataBuilder
import org.scalatest.flatspec.AnyFlatSpec

class FinisherTestSpec extends AnyFlatSpec {

  val data = ContentProvider.parquetData.limit(5)
  import data.sparkSession.implicits._

  val documentAssembler = new DocumentAssembler()
    .setInputCol("text")
    .setOutputCol("document")

  val tokenizer = new Tokenizer()
    .setInputCols(Array("document"))
    .setOutputCol("token")

  val embeddings = new WordEmbeddings()
    .setInputCols("document", "token")
    .setOutputCol("embeddings")
    .setStoragePath("src/test/resources/random_embeddings_dim4.txt", "TEXT")
    .setStorageRef("random_4")
    .setDimension(4)

  "A Finisher with default settings" should "return clean results" taggedAs FastTest in {

    val finisher = new Finisher()
      .setInputCols("token", "embeddings")
      .setOutputAsArray(false)
      .setAnnotationSplitSymbol("@")
      .setValueSplitSymbol("#")

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, embeddings, finisher))

    val result = pipeline.fit(data).transform(data)

    assert(
      result.columns.length == 5,
      "because finisher did not clean annotations or did not return proper columns")
    result
      .select("finished_token")
      .as[String]
      .collect
      .foreach(s => assert(s.contains("@"), "because @ separator string was not found"))
  }

  "A Finisher with default settings without split parameters" should "return clean results" taggedAs FastTest in {

    val finisher = new Finisher()
      .setInputCols("token", "embeddings")
      .setOutputAsArray(false)
      .setIncludeMetadata(false)

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, embeddings, finisher))

    val result = pipeline.fit(data).transform(data)

    assert(
      result.columns.length == 5,
      "because finisher did not clean annotations or did not return proper columns")
    result
      .select("finished_token")
      .as[String]
      .collect
      .foreach(s => assert(s.contains("@"), "because @ separator string was not found"))
  }

  "A Finisher with custom settings" should "behave accordingly" taggedAs FastTest in {

    val finisher = new Finisher()
      .setInputCols("token", "embeddings")
      .setOutputCols("token_out", "embeddings_out")
      .setOutputAsArray(false)
      .setAnnotationSplitSymbol("%")
      .setValueSplitSymbol("&")
      .setCleanAnnotations(false)
      .setIncludeMetadata(true)

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, embeddings, finisher))

    val result = pipeline.fit(data).transform(data)

    assert(
      result.columns.length == 8,
      "because finisher removed annotations or did not return proper columns")
    assert(result.columns.contains("token_out"))
    result
      .select("token_out")
      .as[String]
      .collect
      .foreach(s => assert(s.contains("%"), "because % separator string was not found"))
    result
      .select("token_out")
      .as[String]
      .collect
      .foreach(s => assert(s.contains("->"), "because -> key value was not found"))

  }

  "A Finisher that keeps annotations" should "preserve inherited schema metadata" taggedAs FastTest in {
    val pipeline = new Pipeline().setStages(Array(documentAssembler, tokenizer))
    val annotated = pipeline.fit(data).transform(data)
    val customMetadata = new MetadataBuilder().putString("customMetadata", "kept").build()
    val input = annotated.withColumn("text", col("text").as("text", customMetadata))

    val finisher = new Finisher()
      .setInputCols("token")
      .setOutputCols("token_out")
      .setCleanAnnotations(false)

    val result = finisher.transform(input)

    result.select("token_out").collect()
    input.schema.fields.foreach { field =>
      assert(result.schema(field.name).metadata == field.metadata)
    }
  }

  "A Finisher with array output" should "behave accordingly with SparkML StopWords" taggedAs FastTest in {

    val finisher = new Finisher()
      .setInputCols("token", "embeddings")
      .setOutputCols("token_out", "embeddings_out")
      .setOutputAsArray(true)

    val stopWords = new StopWordsRemover()
      .setInputCol("token_out")
      .setOutputCol("stopped")

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, embeddings, finisher, stopWords))

    val result = pipeline.fit(data).transform(data)

    assert(
      result.columns.length == 6,
      "because finisher removed annotations or did not return proper columns")
    assert(result.columns.contains("stopped"))

  }

  "A Finisher with array output and metadata" should "return metadata columns" taggedAs FastTest in {

    val finisher = new Finisher()
      .setInputCols("token", "embeddings")
      .setOutputCols("token_out", "embeddings_out")
      .setOutputAsArray(true)
      .setIncludeMetadata(true)

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, embeddings, finisher))

    val result = pipeline.fit(data).transform(data)

    assert(
      result.columns.length == 7,
      "because finisher did not return finished metadata columns")
    assert(result.columns.contains("token_out_metadata"))
    assert(result.columns.contains("embeddings_out_metadata"))

    // one (key, value) pair per annotation's entry, so every token keeps its own sentence id
    result
      .select("token_out", "token_out_metadata")
      .collect()
      .foreach { row =>
        val sentenceIds = row.getSeq[Row](1).filter(_.getString(0) == "sentence")
        assert(sentenceIds.length == row.getSeq[String](0).length)
      }

  }

}
