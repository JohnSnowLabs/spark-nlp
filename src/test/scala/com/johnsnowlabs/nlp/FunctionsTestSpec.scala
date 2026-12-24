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

import com.johnsnowlabs.nlp.annotator.{PerceptronApproach, Tokenizer}
import com.johnsnowlabs.nlp.training.POS
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.tags.FastTest
import org.apache.spark.ml.Pipeline
import org.apache.spark.sql.functions.{col, lit}
import org.apache.spark.sql.types.{ArrayType, MetadataBuilder}
import org.junit.Assert.assertEquals
import org.scalatest.flatspec.AnyFlatSpec

class FunctionsTestSpec extends AnyFlatSpec {

  "functions in functions" should "work successfully" taggedAs FastTest in {

    import com.johnsnowlabs.nlp.util.io.ResourceHelper.spark.implicits._

    val trainingPerceptronDF = POS().readDataset(
      ResourceHelper.spark,
      "src/test/resources/anc-pos-corpus-small/",
      "|",
      "tags")

    val documentAssembler = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val tokenizer = new Tokenizer()
      .setInputCols(Array("document"))
      .setOutputCol("token")

    val pos = new PerceptronApproach()
      .setInputCols("document", "token")
      .setOutputCol("pos")
      .setPosColumn("tags")
      .setNIterations(3)

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, tokenizer, pos))

    val model = pipeline.fit(trainingPerceptronDF)
    val data = model.transform(Seq("Peter is a very good and compromised person.").toDF("text"))

    import functions._

    val mapped = data.mapAnnotationsCol(
      "pos",
      "modpos",
      "pos",
      (annotations: Seq[Annotation]) => {
        annotations.filter(_.result == "JJ")
      })

    val modified = data.mapAnnotationsCol(
      "pos",
      "modpos",
      "pos",
      (_: Seq[Annotation]) => {
        "hello world"
      })

    val filtered = data.filterByAnnotationsCol(
      "pos",
      (annotations: Seq[Annotation]) => {
        annotations.exists(_.result == "JJ")
      })

    import org.apache.spark.sql.functions.col

    val udfed = data.select(mapAnnotations((annotations: Seq[Annotation]) => {
      annotations.filter(_.result == "JJ")
    })(col("pos")))

    val udfed2 = data.select(mapAnnotationsStrict((annotations: Seq[Annotation]) => {
      annotations.filter(_.result == "JJ")
    })(col("pos")))

    mapped.show(1)
    modified.show(1)
    filtered.show(1)
    udfed.show(1)
    udfed2.show(1)
  }

  "A mapAnnotationsCol" should "transform document to lower case" in {
    import SparkAccessor.spark.implicits._
    val df = Seq(("Pablito clavo un palito"), ("Un clavito chiquitillo")).toDS.toDF("text")

    val documentAssembler = new DocumentAssembler()
      .setInputCol("text")

    val lower = (annotations: Seq[Annotation]) => {
      annotations.map(an => an.copy(result = an.result.toLowerCase))
    }
    import functions._

    val lowerDf = documentAssembler
      .transform(df.select("text"))
      .mapAnnotationsCol[Seq[Annotation]](Seq("document"), "tail_document", "document", lower)
    val tail_annotation =
      Annotation.collect(lowerDf, "tail_document").flatten.toSeq.sortBy(_.begin)
    assertEquals(tail_annotation.head.result, "pablito clavo un palito")
    assertEquals(tail_annotation.last.result, "un clavito chiquitillo")
  }

  "A mapAnnotationsCol" should "transform 2 documents columns to lower case" in {
    import SparkAccessor.spark.implicits._
    val df = Seq(
      ("Pablito clavo un palito", "Tres tristes tigres"),
      ("Un clavito chiquitillo", "Comian trigo en un trigal")).toDS.toDF("text", "text2")

    val documentAssembler = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")
    val documentAssembler2 = new DocumentAssembler()
      .setInputCol("text2")
      .setOutputCol("document2")
    val df2Documents = documentAssembler.transform(df)

    val lower = (annotations: Seq[Annotation]) => {
      annotations.map(an => an.copy(result = an.result.toLowerCase))
    }

    import functions._
    val lowerDf = documentAssembler2
      .transform(df2Documents)
      .mapAnnotationsCol[Seq[Annotation]](
        Seq("document", "document2"),
        "tail_document",
        "document",
        lower)
    val tail_annotation =
      Annotation.collect(lowerDf, "tail_document").flatten.toSeq.sortBy(_.begin)
    assertEquals(tail_annotation.head.result, "pablito clavo un palito")
    assertEquals(tail_annotation(1).result, "tres tristes tigres")
    assertEquals(tail_annotation(2).result, "un clavito chiquitillo")
    assertEquals(tail_annotation.last.result, "comian trigo en un trigal")
  }

  "A mapAnnotationsCol" should "preserve schema metadata and exact top-level columns" in {
    import SparkAccessor.spark.implicits._
    import functions._

    val documentMetadata = new MetadataBuilder()
      .putString("annotatorType", AnnotatorType.DOCUMENT)
      .putString("custom", "document-metadata")
      .build()
    val specialColumnMetadata = new MetadataBuilder()
      .putString("custom", "special-column-metadata")
      .build()

    val input = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")
      .transform(Seq("Metadata must survive").toDF("text"))
      .withColumn("document", col("document").as("document", documentMetadata))
      .withColumn("patient.id", lit("patient").as("patient.id", specialColumnMetadata))
      .withColumn("note`id", lit("note").as("note`id", specialColumnMetadata))

    val mapped = input.mapAnnotationsCol[Seq[Annotation]](
      "document",
      "tail_document",
      AnnotatorType.DOCUMENT,
      identity)

    assert(mapped.schema("document").metadata.getString("custom") == "document-metadata")
    assert(
      mapped
        .schema("tail_document")
        .metadata
        .getString("annotatorType") == AnnotatorType.DOCUMENT)
    assert(mapped.schema("patient.id").metadata.getString("custom") == "special-column-metadata")
    assert(mapped.schema("note`id").metadata.getString("custom") == "special-column-metadata")

    val specialColumnValues =
      mapped.select(mapped.col("`patient.id`"), mapped.col("`note``id`")).head()
    assert(specialColumnValues.getString(0) == "patient")
    assert(specialColumnValues.getString(1) == "note")
    assert(
      Annotation.collect(mapped, "tail_document").flatten.map(_.result).toSeq ==
        Seq("Metadata must survive"))
  }

  "A mapAnnotationsCol" should "write an Option as a nullable value" taggedAs FastTest in {
    import SparkAccessor.spark.implicits._
    import functions._

    val input = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")
      .transform(Seq("keep", "drop").toDF("text"))

    val mapped = input.mapAnnotationsCol[Option[String]](
      "document",
      "kept",
      AnnotatorType.DOCUMENT,
      (annotations: Seq[Annotation]) => annotations.map(_.result).find(_ == "keep"))

    assert(
      mapped.select("text", "kept").as[(String, String)].collect().toMap ==
        Map("keep" -> "keep", "drop" -> null))
  }

  "A mapAnnotationsCol" should "write an Option of annotations as annotations" taggedAs FastTest in {
    import SparkAccessor.spark.implicits._
    import functions._

    val input = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")
      .transform(Seq("keep", "drop").toDF("text"))

    val mapped = input.mapAnnotationsCol[Option[Seq[Annotation]]](
      "document",
      "kept",
      AnnotatorType.DOCUMENT,
      (annotations: Seq[Annotation]) =>
        Some(annotations.filter(_.result == "keep")).filter(_.nonEmpty))

    assert(mapped.schema("kept").dataType == Annotation.arrayType)
    assert(
      Annotation.collect(mapped, "kept").map(_.map(_.result).toSeq).toSeq == Seq(
        Seq("keep"),
        Seq()))
  }

  "A filterByAnnotationsCol" should "preserve schema metadata" in {
    import SparkAccessor.spark.implicits._
    import functions._

    val documentMetadata = new MetadataBuilder()
      .putString("annotatorType", AnnotatorType.DOCUMENT)
      .putString("custom", "document-metadata")
      .build()

    val input = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")
      .transform(Seq("Metadata must survive filtering").toDF("text"))
      .withColumn("document", col("document").as("document", documentMetadata))

    val filtered = input.filterByAnnotationsCol("document", _.nonEmpty)

    assert(
      filtered.schema("document").metadata.getString("annotatorType") ==
        AnnotatorType.DOCUMENT)
    assert(filtered.schema("document").metadata.getString("custom") == "document-metadata")
    assert(
      Annotation.collect(filtered, "document").flatten.map(_.result).toSeq ==
        Seq("Metadata must survive filtering"))
  }

}
