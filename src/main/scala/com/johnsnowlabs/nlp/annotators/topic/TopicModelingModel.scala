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
import com.johnsnowlabs.nlp.serialization.StructFeature
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{
  Annotation,
  AnnotatorModel,
  AnnotatorType,
  HasSimpleAnnotate,
  ParamsAndFeaturesReadable,
  ParamsAndFeaturesWritable
}
import org.apache.spark.ml.param.{DoubleParam, Param, ParamValidators, Params}
import org.apache.spark.ml.util.Identifiable
import org.apache.spark.sql.DataFrame

/** Parameters shared by [[TopicModelingApproach]] and [[TopicModelingModel]]. */
trait HasTopicModelingParams extends Params {

  /** Minimum cosine similarity to the closest topic. Annotations below it get the outlier topic
    * `-1` (Default: `0.0`)
    *
    * @group param
    */
  val outlierThreshold = new DoubleParam(
    this,
    "outlierThreshold",
    "Minimum cosine similarity to the closest topic, below which an annotation gets topic -1",
    ParamValidators.inRange(-1.0, 1.0))

  /** @group setParam */
  def setOutlierThreshold(value: Double): this.type = set(outlierThreshold, value)

  /** @group getParam */
  def getOutlierThreshold: Double = $(outlierThreshold)

  /** Whether to output one topic per input embedding (`"chunk"`) or one topic mix per row
    * (`"document"`) (Default: `"chunk"`)
    *
    * @group param
    */
  val outputLevel = new Param[String](
    this,
    "outputLevel",
    "Output one topic per input embedding (chunk) or one topic mix per row (document)",
    ParamValidators.inArray(Array("chunk", "document")))

  /** @group setParam */
  def setOutputLevel(value: String): this.type = set(outputLevel, value)

  /** @group getParam */
  def getOutputLevel: String = $(outputLevel)

  setDefault(outlierThreshold -> 0.0, outputLevel -> "chunk")
}

/** Topic model trained by [[TopicModelingApproach]]. For usage and examples see the documentation
  * of the main class.
  *
  * Every `SENTENCE_EMBEDDINGS` annotation with text and a finite, non-zero vector gets the topic
  * whose average embedding is the most similar by cosine similarity. The output is a `CATEGORY`
  * annotation with the topic label as its result and the `topic` id, its `keywords` and a `score`
  * in its metadata. With `outputLevel` set to `"chunk"` the `score` is the cosine similarity to
  * the topic. With `"document"`, a single annotation per row holds the dominant topic, its
  * `score` is the dominant topic's share of the row, and the share of every topic (weighted by
  * the length of each chunk) is in its metadata.
  *
  * The learned topics can be inspected with [[getTopicInfo]].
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
class TopicModelingModel(override val uid: String)
    extends AnnotatorModel[TopicModelingModel]
    with HasSimpleAnnotate[TopicModelingModel]
    with HasTopicModelingParams
    with ParamsAndFeaturesWritable {

  def this() = this(Identifiable.randomUID("TopicModelingModel"))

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

  val topicIds = new StructFeature[Array[Int]](this, "topicIds")
  val topicEmbeddings = new StructFeature[Array[Array[Float]]](this, "topicEmbeddings")
  val topicSizes = new StructFeature[Array[Long]](this, "topicSizes")
  val topicWords = new StructFeature[Array[Array[String]]](this, "topicWords")
  val topicWordScores = new StructFeature[Array[Array[Float]]](this, "topicWordScores")
  val topicLabels = new StructFeature[Array[String]](this, "topicLabels")

  private[topic] def setTopics(
      ids: Array[Int],
      embeddings: Array[Array[Float]],
      sizes: Array[Long],
      words: Array[Array[String]],
      scores: Array[Array[Float]],
      labels: Array[String]): this.type = {
    set(topicIds, ids)
    set(topicEmbeddings, embeddings)
    set(topicSizes, sizes)
    set(topicWords, words)
    set(topicWordScores, scores)
    set(topicLabels, labels)
  }

  /** One row per topic with its id, number of annotations seen during training, label, keywords
    * and their c-TF-IDF scores. Topic `-1` holds the outliers.
    */
  def getTopicInfo: DataFrame = {
    val spark = ResourceHelper.spark
    import spark.implicits._
    val ids = $$(topicIds)
    val sizes = $$(topicSizes)
    val labels = $$(topicLabels)
    val words = $$(topicWords)
    val scores = $$(topicWordScores)
    ids.indices
      .map(i => (ids(i), sizes(i), labels(i), words(i).toSeq, scores(i).toSeq))
      .toDF("topic", "size", "label", "keywords", "scores")
      .orderBy("topic")
  }

  @transient private lazy val centroidPositions: Array[Int] =
    $$(topicEmbeddings).indices.filter(i => $$(topicEmbeddings)(i).nonEmpty).toArray

  @transient private lazy val centroids: Array[Array[Float]] =
    centroidPositions.map($$(topicEmbeddings)(_))

  @transient private lazy val outlierPosition: Int = $$(topicIds).indexOf(-1)

  @transient private lazy val keywords: Array[String] = $$(topicWords).map(_.mkString(","))

  private def label(position: Int): String =
    if (isOutlier(position)) "-1" else $$(topicLabels)(position)

  private def isOutlier(position: Int): Boolean = position < 0 || $$(topicIds)(position) == -1

  private def topicMetadata(position: Int, score: Double): Map[String, String] = Map(
    "topic" -> (if (position >= 0) $$(topicIds)(position) else -1).toString,
    "score" -> score.toFloat.toString,
    "keywords" -> (if (position >= 0) keywords(position) else ""))

  /** Position of the closest topic (or of the outlier topic) and its cosine similarity. */
  private def closestTopic(embeddings: Array[Float]): (Int, Double) = {
    require(
      embeddings.length == centroids.head.length,
      s"Embeddings of size ${embeddings.length} do not match the ${centroids.head.length} " +
        "dimensions this model was trained on. Use the same embeddings annotator as in training.")
    val (closest, score) =
      TopicModelingModel.closest(TopicModelingModel.normalize(embeddings), centroids)
    if (score < $(outlierThreshold)) (outlierPosition, score)
    else (centroidPositions(closest), score)
  }

  override def annotate(annotations: Seq[Annotation]): Seq[Annotation] = {
    val tagged = annotations
      .filter(TopicModelingModel.isTaggable)
      .map(a => (a, closestTopic(a.embeddings)))

    if (tagged.isEmpty) Seq.empty
    else if ($(outputLevel) == "document") Seq(documentTopics(tagged))
    else
      tagged.map { case (a, (position, score)) =>
        Annotation(
          outputAnnotatorType,
          a.begin,
          a.end,
          label(position),
          a.metadata ++ topicMetadata(position, score))
      }
  }

  private def documentTopics(tagged: Seq[(Annotation, (Int, Double))]): Annotation = {
    val weights = tagged.map { case (a, (position, _)) =>
      (position, math.max(a.end - a.begin + 1, 1).toDouble)
    }
    val total = weights.map(_._2).sum
    val shares = weights
      .groupBy(_._1)
      .map { case (position, w) => position -> w.map(_._2).sum / total }
      .toSeq
      .sortBy { case (position, share) => (-share, isOutlier(position), position) }
    val (dominant, share) = shares.head
    Annotation(
      outputAnnotatorType,
      tagged.map(_._1.begin).min,
      tagged.map(_._1.end).max,
      label(dominant),
      topicMetadata(dominant, share) ++ shares.map { case (position, s) =>
        label(position) -> s.toFloat.toString
      })
  }
}

trait ReadableTopicModelingModel extends ParamsAndFeaturesReadable[TopicModelingModel]

/** This is the companion object of [[TopicModelingModel]]. Please refer to that class for the
  * documentation.
  */
object TopicModelingModel extends ReadableTopicModelingModel {

  /** Sentence embeddings get a topic, in training and tagging alike, only with text and a finite,
    * non-zero vector.
    */
  private[topic] def isTaggable(annotation: Annotation): Boolean =
    annotation.annotatorType == SENTENCE_EMBEDDINGS && annotation.result != null &&
      annotation.result.trim.nonEmpty && annotation.embeddings != null &&
      isFiniteNonZero(annotation.embeddings)

  private def isFiniteNonZero(vector: Array[Float]): Boolean = {
    var nonZero = false
    var i = 0
    while (i < vector.length) {
      val value = vector(i)
      if (value.isNaN || value.isInfinite) return false
      if (value != 0f) nonZero = true
      i += 1
    }
    nonZero
  }

  private[topic] def normalize(vector: Array[Float]): Array[Float] = {
    var sum = 0.0
    var i = 0
    while (i < vector.length) {
      sum += vector(i).toDouble * vector(i)
      i += 1
    }
    val norm = math.sqrt(sum)
    if (norm == 0.0) vector.clone()
    else {
      val normalized = new Array[Float](vector.length)
      i = 0
      while (i < vector.length) {
        normalized(i) = (vector(i) / norm).toFloat
        i += 1
      }
      normalized
    }
  }

  /** Index of the most similar centroid by dot product, and that similarity. */
  private[topic] def closest(
      vector: Array[Float],
      centroids: Array[Array[Float]]): (Int, Double) = {
    var best = 0
    var bestScore = Double.NegativeInfinity
    var c = 0
    while (c < centroids.length) {
      val centroid = centroids(c)
      var dot = 0.0
      var i = 0
      while (i < vector.length) {
        dot += vector(i).toDouble * centroid(i)
        i += 1
      }
      if (dot > bestScore) {
        best = c
        bestScore = dot
      }
      c += 1
    }
    (best, bestScore)
  }
}
