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

package com.johnsnowlabs.nlp.annotators.topic

import com.johnsnowlabs.nlp.AnnotationUtils.AnnotationRow
import com.johnsnowlabs.nlp.AnnotatorType.{SENTENCE_EMBEDDINGS, TOKEN}
import com.johnsnowlabs.nlp.annotators.sbd.pragmatic.SentenceDetector
import com.johnsnowlabs.nlp.annotators.{StopWordsCleaner, Tokenizer}
import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.nlp.embeddings.MiniLMEmbeddings
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{Annotation, LightPipeline}
import com.johnsnowlabs.tags.{FastTest, SlowTest}
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.sql.functions.{col, explode}
import org.apache.spark.sql.types._
import org.apache.spark.sql.{DataFrame, Row}
import org.scalatest.flatspec.AnyFlatSpec

import java.nio.file.Files
import scala.collection.mutable.ArrayBuffer
import scala.util.Random

class TopicModelingTestSpec extends AnyFlatSpec {

  private val spark = ResourceHelper.spark
  import spark.implicits._

  private val vocab = Array(
    Array("football", "goal", "match", "league", "striker"),
    Array("recipe", "flour", "oven", "bake", "sugar"),
    Array("rocket", "orbit", "planet", "launch", "astronaut"))
  private val shared = Array("today", "people")
  private val dimension = 16

  /** A row with one chunk per (planted topic, number of words), and a noisy embedding per chunk
    * pointing along the axis of its topic. Topic -1 gives a chunk with an all-zero embedding and
    * topic -2 one with NaN values.
    */
  private def syntheticRow(id: Int, chunks: Seq[(Int, Int)], random: Random): Row = {
    val embeddings = ArrayBuffer.empty[Annotation]
    val tokens = ArrayBuffer.empty[Annotation]
    var offset = 0
    chunks.zipWithIndex.foreach { case ((topic, numWords), i) =>
      val words =
        if (topic < 0) Seq.fill(numWords)(shared(random.nextInt(2)))
        else Seq.fill(numWords - 1)(vocab(topic)(random.nextInt(5))) :+ shared(random.nextInt(2))
      val begin = offset
      words.foreach { w =>
        tokens += Annotation(TOKEN, offset, offset + w.length - 1, w, Map("sentence" -> s"$i"))
        offset += w.length + 1
      }
      val vector =
        if (topic == -1) new Array[Float](dimension)
        else if (topic == -2) Array.fill(dimension)(Float.NaN)
        else
          Array.tabulate(dimension)(d =>
            ((if (d == topic) 1.0 else 0.0) + random.nextGaussian() * 0.05).toFloat)
      embeddings += Annotation(
        SENTENCE_EMBEDDINGS,
        begin,
        offset - 2,
        words.mkString(" "),
        Map("sentence" -> s"$i"),
        vector)
    }
    Row(id, chunks.head._1, embeddings.map(_.toRow()), tokens.map(_.toRow()))
  }

  private def syntheticData(rows: Seq[Seq[(Int, Int)]], seed: Int): DataFrame = {
    val random = new Random(seed)
    def annotations(annotatorType: String) = new MetadataBuilder()
      .putString("annotatorType", annotatorType)
      .build()
    val schema = StructType(
      Seq(
        StructField("id", IntegerType),
        StructField("planted", IntegerType),
        StructField(
          "embeddings",
          Annotation.arrayType,
          nullable = false,
          annotations(SENTENCE_EMBEDDINGS)),
        StructField("token", Annotation.arrayType, nullable = false, annotations(TOKEN))))
    val data = rows.zipWithIndex.map { case (chunks, id) => syntheticRow(id, chunks, random) }
    spark.createDataFrame(spark.sparkContext.parallelize(data), schema)
  }

  private lazy val singleChunkCorpus =
    syntheticData((0 until 90).map(i => Seq((i % 3, 6))), seed = 7)

  private def approach = new TopicModelingApproach()
    .setInputCols("embeddings", "token")
    .setOutputCol("topic")

  /** Planted topic -> predicted topic id of each chunk. */
  private def predictions(model: TopicModelingModel, data: DataFrame): Array[(Int, Int)] =
    model
      .transform(data)
      .select(col("planted"), explode(col("topic")).as("t"))
      .select(col("planted"), col("t.metadata")("topic").cast("int"))
      .as[(Int, Int)]
      .collect()

  private def assertPlantedTopics(model: TopicModelingModel): Unit = {
    val info = model.getTopicInfo.as[(Int, Long, String, Seq[String], Seq[Float])].collect()
    assert(info.map(_._1).sorted.sameElements(Array(0, 1, 2)))
    assert(info.forall(_._2 == 30))

    val mapping = predictions(model, singleChunkCorpus).distinct
    assert(mapping.length == 3, s"planted topics were split or merged: ${mapping.mkString(", ")}")
    assert(mapping.map(_._2).distinct.length == 3)
    mapping.foreach { case (planted, topic) =>
      val (_, _, label, keywords, scores) = info.find(_._1 == topic).get
      assert(keywords.take(5).toSet == vocab(planted).toSet)
      assert(scores.zip(scores.tail).forall { case (a, b) => a >= b })
      assert(label.startsWith(s"${topic}_"))
    }
  }

  "TopicModelingApproach" should "find the planted topics" taggedAs FastTest in {
    val kMeans = approach.setNumTopics(3).fit(singleChunkCorpus)
    kMeans.getTopicInfo.show(false)
    assertPlantedTopics(kMeans)

    val badVectors = syntheticData(Seq(Seq((-1, 3)), Seq((-2, 3))), seed = 3)
    assertPlantedTopics(approach.setNumTopics(3).fit(singleChunkCorpus.union(badVectors)))

    val allOutliers = intercept[IllegalArgumentException] {
      approach.setNumTopics(3).setOutlierThreshold(0.9999).fit(singleChunkCorpus)
    }
    assert(allOutliers.getMessage.contains("Lower outlierThreshold"))
  }

  "TopicModelingModel" should "tag chunks, summarize documents and reload" taggedAs FastTest in {
    val model = approach.setNumTopics(3).fit(singleChunkCorpus)
    val topicOf = predictions(model, singleChunkCorpus).toMap
    val mixed =
      syntheticData(
        Seq(Seq((0, 9), (2, 3)), Seq((1, 4), (2, 8)), Seq((1, 5), (-1, 3), (-2, 2))),
        seed = 11)

    // the all-zero and NaN chunks of the last row get no topic
    val chunks = model.transform(mixed).select("embeddings", "topic").collect().map { row =>
      (
        Annotation
          .getAnnotations(row, 0)
          .filter(a => a.embeddings.exists(_ != 0f) && !a.embeddings.exists(_.isNaN)),
        Annotation.getAnnotations(row, 1))
    }
    chunks.zip(Seq(Seq(0, 2), Seq(1, 2), Seq(1))).foreach {
      case ((embeddings, topics), planted) =>
        assert(topics.map(_.metadata("topic").toInt) == planted.map(topicOf))
        assert(topics.map(a => (a.begin, a.end)) == embeddings.map(a => (a.begin, a.end)))
    }

    model.setOutputLevel("document")
    val documents = model.transform(mixed).select("topic").collect()
    documents.map(Annotation.getAnnotations(_, 0)).zip(chunks).foreach {
      case (Seq(document), (embeddings, topics)) =>
        val lengths = embeddings.map(a => a.end - a.begin + 1.0)
        val dominant = lengths.indexOf(lengths.max)
        assert(document.metadata("topic") == topics(dominant).metadata("topic"))
        assert(math.abs(document.metadata("score").toDouble - lengths.max / lengths.sum) < 1e-6)
        assert(document.begin == embeddings.head.begin && document.end == embeddings.last.end)
      case (other, _) => fail(s"expected one document annotation, got $other")
    }

    model.setOutputLevel("chunk").setOutlierThreshold(0.9999)
    val outliers = model.transform(mixed).select(explode(col("topic")).as("t"))
    assert(outliers.select("t.result").as[String].collect().forall(_ == "-1"))
    model.setOutlierThreshold(0.0)

    val path = Files.createTempDirectory("topic_model").toString
    model.write.overwrite().save(path)
    val loaded = TopicModelingModel.load(path)
    assert(
      loaded.transform(mixed).select("topic").collect() sameElements
        model.transform(mixed).select("topic").collect())
    assert(
      loaded.getTopicInfo.collect().sameElements(model.getTopicInfo.collect()),
      "topic info changed after reload")
  }

  private val corpus = Seq(
    "The striker scored a late goal to win the football match.",
    "Our team won the league after a tough season of matches.",
    "The goalkeeper saved a penalty in the final minute of the game.",
    "Fans cheered as the players lifted the championship trophy.",
    "The coach changed tactics at half time and the team scored twice.",
    "A young midfielder signed a contract with the football club.",
    "The referee showed a red card after a dangerous tackle.",
    "The tennis player won the tournament in straight sets.",
    "The basketball team lost the playoff game by three points.",
    "Thousands of runners finished the city marathon this morning.",
    "The cricket captain scored a century in the test match.",
    "The striker was injured during training before the derby.",
    "Mix the flour, sugar and butter before you bake the cake.",
    "Preheat the oven and roast the vegetables with olive oil.",
    "This soup recipe needs garlic, onions and fresh tomatoes.",
    "Knead the dough for ten minutes and let the bread rise.",
    "Season the chicken with salt and pepper before grilling it.",
    "Whisk the eggs and milk together to make fluffy pancakes.",
    "Simmer the pasta sauce slowly with basil and oregano.",
    "Bake the cookies until they are golden brown at the edges.",
    "Chop the onions finely and fry them in a hot pan.",
    "The chef added cream and cheese to the creamy risotto.",
    "Let the cake cool before you spread the chocolate frosting.",
    "Marinate the beef overnight with soy sauce and ginger.",
    "The rocket launched the satellite into orbit around the Earth.",
    "Astronauts on the space station repaired a solar panel.",
    "The telescope captured images of a distant galaxy.",
    "Scientists discovered water ice on the surface of Mars.",
    "The probe flew past Jupiter and photographed its moons.",
    "A new rocket engine was tested before the lunar mission.",
    "The astronaut walked on the Moon during the Apollo mission.",
    "Astronomers observed a supernova explosion in a nearby galaxy.",
    "The spacecraft landed safely on the surface of the comet.",
    "Engineers prepared the launch pad for the Mars rover mission.",
    "The planet orbits its star once every three hundred days.",
    "The space agency announced a crewed mission to the Moon.")

  "TopicModelingApproach" should "find the themes of a corpus with MiniLM embeddings" taggedAs SlowTest in {
    val train = corpus.zipWithIndex.map { case (text, i) => (i / 12, text) }.toDF("theme", "text")
    val documentAssembler = new DocumentAssembler().setInputCol("text").setOutputCol("document")
    val sentence = new SentenceDetector().setInputCols("document").setOutputCol("sentence")
    val tokenizer = new Tokenizer().setInputCols("sentence").setOutputCol("token")
    val stopWords = new StopWordsCleaner().setInputCols("token").setOutputCol("clean_token")
    val embeddings = MiniLMEmbeddings
      .pretrained("minilm_l6_v2", "en")
      .setInputCols("sentence")
      .setOutputCol("sentence_embeddings")
    val topics = new TopicModelingApproach()
      .setInputCols("sentence_embeddings", "clean_token")
      .setOutputCol("topic")
      .setNumTopics(3)

    val pipeline = new Pipeline()
      .setStages(Array(documentAssembler, sentence, tokenizer, stopWords, embeddings, topics))
      .fit(train)
    val model = pipeline.stages.last.asInstanceOf[TopicModelingModel]
    model.getTopicInfo.show(false)

    val themeTopics = pipeline
      .transform(train)
      .select(col("theme"), explode(col("topic")).as("t"))
      .select(col("theme"), col("t.metadata")("topic").cast("int"))
      .as[(Int, Int)]
      .collect()
      .distinct
    assert(themeTopics.length == 3, s"themes were split or merged: ${themeTopics.mkString(", ")}")
    assert(themeTopics.map(_._2).distinct.length == 3)
    val keywords = model.getTopicInfo.as[(Int, Long, String, Seq[String], Seq[Float])].collect()
    val expected = Seq(
      Set("team", "scored", "match"),
      Set("cake", "onions", "bake"),
      Set("mission", "moon", "galaxy"))
    themeTopics.foreach { case (theme, topic) =>
      val words = keywords.find(_._1 == topic).get._4.toSet
      assert(expected(theme).subsetOf(words), s"theme $theme got keywords $words")
    }

    val mixed = Seq(
      "The striker scored a late goal in the final match. Whisk the eggs and bake the cake.",
      "Astronauts repaired the space station. The referee stopped the game.").toDF("text")
    val result = pipeline.transform(mixed)
    result.selectExpr("explode(topic) as t").select("t.result", "t.metadata").show(false)
    val chunkTopics = result.select("topic").collect().map { row =>
      Annotation.getAnnotations(row, 0).map(_.metadata("topic").toInt)
    }
    val topicOf = themeTopics.toMap
    assert(chunkTopics.toSeq == Seq(Seq(topicOf(0), topicOf(1)), Seq(topicOf(2), topicOf(0))))

    val light = new LightPipeline(pipeline).fullAnnotate(mixed.as[String].collect())
    assert(
      light.map(_("topic").map(_.asInstanceOf[Annotation].metadata("topic").toInt).toSeq).toSeq
        == chunkTopics.toSeq)

    val path = Files.createTempDirectory("topic_pipeline").toString
    pipeline.write.overwrite().save(path)
    val loaded = PipelineModel.load(path)
    loaded.stages.last.asInstanceOf[TopicModelingModel].setOutputLevel("document")
    val documents = loaded.transform(mixed).select("topic").collect()
    documents.map(Annotation.getAnnotations(_, 0)).foreach { annotations =>
      assert(annotations.length == 1)
      val shares = annotations.head.metadata
        .filter { case (key, _) => !Set("topic", "score", "keywords").contains(key) }
        .values
        .map(_.toDouble)
      assert(math.abs(shares.sum - 1.0) < 1e-5)
    }
  }
}
