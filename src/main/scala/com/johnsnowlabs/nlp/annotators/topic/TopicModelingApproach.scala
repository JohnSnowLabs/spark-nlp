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

import com.johnsnowlabs.nlp.AnnotatorType.{CATEGORY, SENTENCE_EMBEDDINGS, TOKEN}
import com.johnsnowlabs.nlp.{Annotation, AnnotatorApproach, AnnotatorType}
import org.apache.spark.ml.PipelineModel
import org.apache.spark.ml.clustering.KMeans
import org.apache.spark.ml.linalg.{Vector, Vectors}
import org.apache.spark.ml.param.{BooleanParam, IntParam, ParamValidators}
import org.apache.spark.ml.stat.Summarizer
import org.apache.spark.ml.util.{DefaultParamsReadable, Identifiable}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.{Dataset, Row, SparkSession}
import org.apache.spark.storage.StorageLevel

/** Finds topics in a corpus and describes each one with its most representative words, in the
  * style of BERTopic.
  *
  * Training works on the sentence embeddings of the corpus, so the granularity is decided by the
  * pipeline: embed whole documents to get one topic per document, or split them first (for
  * example with [[com.johnsnowlabs.nlp.annotators.DocumentTokenSplitter DocumentTokenSplitter]])
  * to get one topic per chunk. Chunks are recommended for texts longer than the embeddings model
  * can read. During `fit()`:
  *
  *   - the embeddings are clustered into `numTopics` clusters with Spark ML's cosine `KMeans`
  *   - every topic is represented by the normalized average embedding of its cluster
  *   - every embedding of the corpus is assigned to its most similar topic, the same way
  *     [[TopicModelingModel]] does at transform time
  *   - the tokens of each topic are scored with class-based TF-IDF (c-TF-IDF) and the best
  *     `topNWords` become the topic keywords and label
  *
  * Tokens are matched to the embedding they belong to by their character offsets, so any splitter
  * or sentence detector can be used. Words are counted as given, so stop words should be removed
  * with a [[com.johnsnowlabs.nlp.annotators.StopWordsCleaner StopWordsCleaner]] before this
  * annotator. Tokens without letters or digits are ignored.
  *
  * For the produced model see [[TopicModelingModel]].
  *
  * ==Example==
  * {{{
  * import com.johnsnowlabs.nlp.base.DocumentAssembler
  * import com.johnsnowlabs.nlp.annotators.{StopWordsCleaner, Tokenizer}
  * import com.johnsnowlabs.nlp.annotators.topic.{TopicModelingApproach, TopicModelingModel}
  * import com.johnsnowlabs.nlp.embeddings.MiniLMEmbeddings
  * import org.apache.spark.ml.Pipeline
  *
  * val documentAssembler = new DocumentAssembler()
  *   .setInputCol("text")
  *   .setOutputCol("document")
  *
  * val tokenizer = new Tokenizer()
  *   .setInputCols("document")
  *   .setOutputCol("token")
  *
  * val stopWords = new StopWordsCleaner()
  *   .setInputCols("token")
  *   .setOutputCol("clean_token")
  *
  * val embeddings = MiniLMEmbeddings.pretrained()
  *   .setInputCols("document")
  *   .setOutputCol("sentence_embeddings")
  *
  * val topics = new TopicModelingApproach()
  *   .setInputCols("sentence_embeddings", "clean_token")
  *   .setOutputCol("topic")
  *   .setNumTopics(20)
  *
  * val pipeline = new Pipeline()
  *   .setStages(Array(documentAssembler, tokenizer, stopWords, embeddings, topics))
  *
  * val model = pipeline.fit(corpus)
  * model.stages.last.asInstanceOf[TopicModelingModel].getTopicInfo.show(false)
  * model.transform(corpus).selectExpr("explode(topic) as topic").show(false)
  * }}}
  *
  * @param uid
  *   required uid for storing annotator to disk
  * @groupname anno Annotator types
  * @groupdesc anno
  *   Required input and expected output annotator types
  * @groupname Ungrouped Members
  * @groupname param Parameters
  * @groupname setParam Parameter setters
  * @groupname getParam Parameter getters
  * @groupprio param  1
  * @groupprio anno  2
  * @groupprio Ungrouped 3
  * @groupprio setParam  4
  * @groupprio getParam  5
  * @groupdesc param
  *   A list of (hyper-)parameter keys this annotator can take. Users can set and get the
  *   parameter values through setters and getters, respectively.
  */
class TopicModelingApproach(override val uid: String)
    extends AnnotatorApproach[TopicModelingModel]
    with HasTopicModelingParams {

  def this() = this(Identifiable.randomUID("TopicModelingApproach"))

  override val description: String =
    "Finds topics in sentence embeddings and describes them with c-TF-IDF keywords"

  /** Input annotator types: SENTENCE_EMBEDDINGS, TOKEN
    *
    * @group anno
    */
  override val inputAnnotatorTypes: Array[AnnotatorType] = Array(SENTENCE_EMBEDDINGS, TOKEN)

  /** Output annotator type: CATEGORY
    *
    * @group anno
    */
  override val outputAnnotatorType: AnnotatorType = CATEGORY

  /** Number of topics to find (Default: `20`)
    *
    * @group param
    */
  val numTopics =
    new IntParam(this, "numTopics", "Number of topics to find", ParamValidators.gtEq(2))

  /** @group setParam */
  def setNumTopics(value: Int): this.type = set(numTopics, value)

  /** @group getParam */
  def getNumTopics: Int = $(numTopics)

  /** Maximum number of k-means iterations (Default: `20`)
    *
    * @group param
    */
  val maxIter =
    new IntParam(this, "maxIter", "Maximum number of k-means iterations", ParamValidators.gtEq(1))

  /** @group setParam */
  def setMaxIter(value: Int): this.type = set(maxIter, value)

  /** @group getParam */
  def getMaxIter: Int = $(maxIter)

  /** Number of keywords kept per topic (Default: `10`)
    *
    * @group param
    */
  val topNWords =
    new IntParam(this, "topNWords", "Number of keywords kept per topic", ParamValidators.gtEq(1))

  /** @group setParam */
  def setTopNWords(value: Int): this.type = set(topNWords, value)

  /** @group getParam */
  def getTopNWords: Int = $(topNWords)

  /** Whether keywords are case sensitive (Default: `false`)
    *
    * @group param
    */
  val caseSensitive =
    new BooleanParam(this, "caseSensitive", "Whether keywords are case sensitive")

  /** @group setParam */
  def setCaseSensitive(value: Boolean): this.type = set(caseSensitive, value)

  /** @group getParam */
  def getCaseSensitive: Boolean = $(caseSensitive)

  /** Random seed for k-means (Default: `42`)
    *
    * @group param
    */
  val randomSeed = new IntParam(this, "randomSeed", "Random seed")

  /** @group setParam */
  def setRandomSeed(value: Int): this.type = set(randomSeed, value)

  /** @group getParam */
  def getRandomSeed: Int = $(randomSeed)

  setDefault(
    numTopics -> 20,
    maxIter -> 20,
    topNWords -> 10,
    caseSensitive -> false,
    randomSeed -> 42)

  private def inputColumn(dataset: Dataset[_], annotatorType: String): String =
    getInputCols
      .find { name =>
        val metadata = dataset.schema(name).metadata
        metadata.contains("annotatorType") && metadata.getString("annotatorType") == annotatorType
      }
      .getOrElse(throw new IllegalArgumentException(
        s"TopicModelingApproach needs an input column of type $annotatorType"))

  override def train(
      dataset: Dataset[_],
      recursivePipeline: Option[PipelineModel]): TopicModelingModel = {
    val lowercase = ! $(caseSensitive)
    val units = dataset
      .select(inputColumn(dataset, SENTENCE_EMBEDDINGS), inputColumn(dataset, TOKEN))
      .rdd
      .flatMap(row => TopicModelingApproach.units(row, lowercase))
      .persist(StorageLevel.MEMORY_AND_DISK_SER)
    try {
      require(
        !units.isEmpty(),
        "TopicModelingApproach received no sentence embeddings. " +
          "Make sure the embeddings column is populated.")
      buildModel(units, kMeansCentroids(units, dataset.sparkSession))
    } finally units.unpersist()
  }

  private def kMeansCentroids(
      units: RDD[(Array[Float], Array[String])],
      spark: SparkSession): Array[Array[Float]] = {
    val vectors = spark
      .createDataFrame(
        units.map(u => Tuple1(Vectors.dense(TopicModelingApproach.toDoubles(u._1)))))
      .toDF("vector")
    // KMeans caches its own copy of the vectors, so they are not persisted here
    val kMeans = new KMeans()
      .setK($(numTopics))
      .setMaxIter($(maxIter))
      .setSeed($(randomSeed).toLong)
      .setDistanceMeasure("cosine")
      .setFeaturesCol("vector")
      .setPredictionCol("cluster")
      .fit(vectors)
    kMeans
      .transform(vectors)
      .groupBy("cluster")
      .agg(Summarizer.mean(col("vector")).alias("mean"))
      .collect()
      .sortBy(_.getInt(0))
      .map(row => TopicModelingModel.normalize(row.getAs[Vector](1).toArray.map(_.toFloat)))
  }

  private def buildModel(
      units: RDD[(Array[Float], Array[String])],
      centroids: Array[Array[Float]]): TopicModelingModel = {
    val threshold = $(outlierThreshold)
    val broadcast = units.sparkContext.broadcast(centroids)
    val assigned = units
      .map { case (vector, words) =>
        val (closest, score) = TopicModelingModel.closest(vector, broadcast.value)
        (if (score < threshold) -1 else closest, words)
      }
      .persist(StorageLevel.MEMORY_AND_DISK_SER)
    try {
      val sizes = assigned.map(_._1).countByValue()
      // Topic 0 is the largest, as in BERTopic. Clusters that got no annotation are dropped.
      val kept = centroids.indices.filter(sizes.contains).sortBy(i => (-sizes(i), i))
      require(
        kept.nonEmpty,
        s"No embedding reached outlierThreshold = $threshold, so no topic is left. " +
          "Lower outlierThreshold.")
      if (kept.length < $(numTopics))
        logWarning(
          s"Found ${kept.length} topics instead of numTopics = ${$(numTopics)}, " +
            "because the other clusters got no annotation.")
      val newId = kept.zipWithIndex.toMap + (-1 -> -1)
      val words =
        ClassTfIdf.topWords(assigned.map { case (c, w) => (newId(c), w) }, $(topNWords))

      val outlier = if (sizes.contains(-1)) Seq(-1) else Seq.empty
      val ids = (outlier ++ kept.indices).toArray
      val embeddings = (outlier.map(_ => Array.empty[Float]) ++ kept.map(centroids(_))).toArray
      val counts = (outlier.map(_ => sizes(-1)) ++ kept.map(sizes(_))).toArray
      val topWords = ids.map(id => words.getOrElse(id, Array.empty[(String, Double)]))
      new TopicModelingModel().setTopics(
        ids,
        embeddings,
        counts,
        topWords.map(_.map(_._1)),
        topWords.map(_.map(_._2.toFloat)),
        ids.zip(topWords).map { case (id, w) =>
          (id.toString +: w.take(4).map(_._1)).mkString("_")
        })
    } finally {
      assigned.unpersist()
      broadcast.destroy()
    }
  }
}

/** This is the companion object of [[TopicModelingApproach]]. Please refer to that class for the
  * documentation.
  */
object TopicModelingApproach extends DefaultParamsReadable[TopicModelingApproach] {

  private def annotations(row: Row, i: Int): Seq[Annotation] =
    Option(row.getSeq[Row](i)).getOrElse(Seq.empty).map(Annotation(_))

  /** Normalized embedding and words of every taggable embedding annotation of a row. A token
    * belongs to the annotation its first character falls in.
    */
  private[topic] def units(row: Row, lowercase: Boolean): Seq[(Array[Float], Array[String])] = {
    val embeddings = annotations(row, 0).filter(TopicModelingModel.isTaggable)
    if (embeddings.isEmpty) Seq.empty
    else {
      val tokens = annotations(row, 1).sortBy(_.begin).toArray
      val begins = tokens.map(_.begin)
      val words = tokens.map(t => if (lowercase) t.result.toLowerCase else t.result)
      embeddings.map { e =>
        var from = java.util.Arrays.binarySearch(begins, e.begin)
        if (from < 0) from = -from - 1
        else while (from > 0 && begins(from - 1) == e.begin) from -= 1
        var to = from
        while (to < begins.length && begins(to) <= e.end) to += 1
        (
          TopicModelingModel.normalize(e.embeddings),
          words.slice(from, to).filter(_.exists(Character.isLetterOrDigit)))
      }
    }
  }

  private[topic] def toDoubles(vector: Array[Float]): Array[Double] = {
    val doubles = new Array[Double](vector.length)
    var i = 0
    while (i < vector.length) {
      doubles(i) = vector(i)
      i += 1
    }
    doubles
  }
}
