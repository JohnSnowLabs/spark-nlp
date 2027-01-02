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

import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel

/** Class-based TF-IDF with the defaults of BERTopic's `ClassTfidfTransformer`.
  *
  * All words of a topic are treated as one document. `tf` is the word count L1-normalized per
  * topic and `idf = log(1 + A / f)`, where `A` is the average number of words per topic
  * (truncated to an integer) and `f` the frequency of the word across all topics.
  */
private[topic] object ClassTfIdf {

  private val byScore: Ordering[(String, Double)] =
    Ordering.by[(String, Double), (Double, String)](w => (-w._2, w._1))

  private def keepTop(words: Array[(String, Double)], n: Int): Array[(String, Double)] =
    if (words.length <= n) words else words.sorted(byScore).take(n)

  /** Top `topN` words with a positive score for every topic, best first. */
  def topWords(
      topicWords: RDD[(Int, Array[String])],
      topN: Int): Map[Int, Array[(String, Double)]] = {
    val counts = topicWords
      .flatMap { case (topic, words) => words.map(word => ((topic, word), 1L)) }
      .reduceByKey(_ + _)
      .persist(StorageLevel.MEMORY_AND_DISK)
    try {
      val totals = counts
        .map { case ((topic, _), count) => (topic, count) }
        .reduceByKey(_ + _)
        .collectAsMap()
        .toMap
      if (totals.isEmpty) Map.empty
      else {
        val avgWords = math.floor(totals.values.sum.toDouble / totals.size)
        // one shuffle by word gives its frequency across topics and its score in each topic
        counts
          .map { case ((topic, word), count) => (word, (topic, count)) }
          .groupByKey()
          .flatMap { case (word, topicCounts) =>
            val idf = math.log(avgWords / topicCounts.map(_._2).sum + 1.0)
            topicCounts.map { case (topic, count) =>
              (topic, (word, count.toDouble / totals(topic) * idf))
            }
          }
          .filter(_._2._2 > 0.0)
          .aggregateByKey(Array.empty[(String, Double)])(
            (top, word) => keepTop(top :+ word, topN),
            (a, b) => keepTop(a ++ b, topN))
          .collectAsMap()
          .map { case (topic, words) => topic -> words.sorted(byScore) }
          .toMap
      }
    } finally counts.unpersist()
  }
}
