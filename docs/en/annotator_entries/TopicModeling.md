{%- capture title -%}
TopicModeling
{%- endcapture -%}

{%- capture model_description -%}
Topic model trained by `TopicModelingApproach`.

Every `SENTENCE_EMBEDDINGS` annotation with text and a finite, non-zero vector gets the topic whose
average embedding is the most similar by cosine similarity. The output is a `CATEGORY` annotation with the
topic label as its result and the `topic` id, its `keywords` and a `score` (the cosine similarity
to the topic) in its metadata. Annotations whose similarity is below `outlierThreshold` get the
outlier topic `-1`.

With `outputLevel` set to `"document"`, a single annotation per row holds the dominant topic, its
`score` is the dominant topic's share of the row, and the share of every topic (weighted by the
length of each chunk) is in its metadata.

`getTopicInfo()` returns the learned topics with their size, label, keywords and c-TF-IDF scores.

For training and examples see `TopicModelingApproach`.
{%- endcapture -%}

{%- capture model_input_anno -%}
SENTENCE_EMBEDDINGS, TOKEN
{%- endcapture -%}

{%- capture model_output_anno -%}
CATEGORY
{%- endcapture -%}

{%- capture model_python_example -%}
from sparknlp.annotator import TopicModelingModel

topics = TopicModelingModel.load("/tmp/topic_model") \
    .setInputCols(["sentence_embeddings", "clean_token"]) \
    .setOutputCol("topic") \
    .setOutputLevel("document")

topics.getTopicInfo().show(truncate=False)
{%- endcapture -%}

{%- capture model_scala_example -%}
import com.johnsnowlabs.nlp.annotators.topic.TopicModelingModel

val topics = TopicModelingModel.load("/tmp/topic_model")
  .setInputCols("sentence_embeddings", "clean_token")
  .setOutputCol("topic")
  .setOutputLevel("document")

topics.getTopicInfo.show(false)
{%- endcapture -%}

{%- capture model_api_link -%}
[TopicModelingModel](/api/com/johnsnowlabs/nlp/annotators/topic/TopicModelingModel)
{%- endcapture -%}

{%- capture model_python_api_link -%}
[TopicModelingModel](/api/python/reference/autosummary/sparknlp/annotator/topic/topic_modeling/index.html#sparknlp.annotator.topic.topic_modeling.TopicModelingModel)
{%- endcapture -%}

{%- capture model_source_link -%}
[TopicModelingModel](https://github.com/JohnSnowLabs/spark-nlp/tree/master/src/main/scala/com/johnsnowlabs/nlp/annotators/topic/TopicModelingModel.scala)
{%- endcapture -%}

{%- capture approach_description -%}
Finds topics in a corpus and describes each one with its most representative words, in the style
of [BERTopic](https://github.com/MaartenGr/BERTopic).

Training works on the sentence embeddings of the corpus, so the granularity is decided by the
pipeline: embed whole documents to get one topic per document, or split them first (for example
with `DocumentTokenSplitter` or `SentenceDetector`) to get one topic per chunk. Chunks are
recommended for texts longer than the embeddings model can read. During `fit()`:

- the embeddings are clustered into `numTopics` clusters with Spark ML's cosine `KMeans`
- every topic is represented by the normalized average embedding of its cluster
- every embedding of the corpus is assigned to its most similar topic, the same way the model
  does at transform time
- the tokens of each topic are scored with class-based TF-IDF (c-TF-IDF) and the best
  `topNWords` become the topic keywords and label

Tokens are matched to the embedding they belong to by their character offsets, so any splitter
or sentence detector can be used. Stop words should be removed with a `StopWordsCleaner` before
this annotator.
{%- endcapture -%}

{%- capture approach_input_anno -%}
SENTENCE_EMBEDDINGS, TOKEN
{%- endcapture -%}

{%- capture approach_output_anno -%}
CATEGORY
{%- endcapture -%}

{%- capture approach_python_example -%}
import sparknlp
from sparknlp.base import *
from sparknlp.annotator import *
from pyspark.ml import Pipeline

corpus = spark.createDataFrame([
    ["The striker scored a late goal to win the football match."],
    ["Our team won the league after a tough season of matches."],
    ["Mix the flour, sugar and butter before you bake the cake."],
    ["Preheat the oven and roast the vegetables with olive oil."],
    ["The rocket launched the satellite into orbit around the Earth."],
    ["Astronauts on the space station repaired a solar panel."],
]).toDF("text")

documentAssembler = DocumentAssembler() \
    .setInputCol("text") \
    .setOutputCol("document")

sentence = SentenceDetector() \
    .setInputCols(["document"]) \
    .setOutputCol("sentence")

tokenizer = Tokenizer() \
    .setInputCols(["sentence"]) \
    .setOutputCol("token")

stopWords = StopWordsCleaner() \
    .setInputCols(["token"]) \
    .setOutputCol("clean_token")

embeddings = MiniLMEmbeddings.pretrained() \
    .setInputCols(["sentence"]) \
    .setOutputCol("sentence_embeddings")

topics = TopicModelingApproach() \
    .setInputCols(["sentence_embeddings", "clean_token"]) \
    .setOutputCol("topic") \
    .setNumTopics(3)

pipeline = Pipeline(stages=[
    documentAssembler, sentence, tokenizer, stopWords, embeddings, topics
])

model = pipeline.fit(corpus)
model.stages[-1].getTopicInfo().show(truncate=False)
model.transform(corpus).selectExpr("explode(topic) as topic") \
    .select("topic.result", "topic.metadata") \
    .show(truncate=False)
{%- endcapture -%}

{%- capture approach_scala_example -%}
import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.nlp.annotators.sbd.pragmatic.SentenceDetector
import com.johnsnowlabs.nlp.annotators.{StopWordsCleaner, Tokenizer}
import com.johnsnowlabs.nlp.annotators.topic.{TopicModelingApproach, TopicModelingModel}
import com.johnsnowlabs.nlp.embeddings.MiniLMEmbeddings
import org.apache.spark.ml.Pipeline

import spark.implicits._

val corpus = Seq(
  "The striker scored a late goal to win the football match.",
  "Our team won the league after a tough season of matches.",
  "Mix the flour, sugar and butter before you bake the cake.",
  "Preheat the oven and roast the vegetables with olive oil.",
  "The rocket launched the satellite into orbit around the Earth.",
  "Astronauts on the space station repaired a solar panel.").toDF("text")

val documentAssembler = new DocumentAssembler()
  .setInputCol("text")
  .setOutputCol("document")

val sentence = new SentenceDetector()
  .setInputCols("document")
  .setOutputCol("sentence")

val tokenizer = new Tokenizer()
  .setInputCols("sentence")
  .setOutputCol("token")

val stopWords = new StopWordsCleaner()
  .setInputCols("token")
  .setOutputCol("clean_token")

val embeddings = MiniLMEmbeddings.pretrained()
  .setInputCols("sentence")
  .setOutputCol("sentence_embeddings")

val topics = new TopicModelingApproach()
  .setInputCols("sentence_embeddings", "clean_token")
  .setOutputCol("topic")
  .setNumTopics(3)

val pipeline = new Pipeline().setStages(
  Array(documentAssembler, sentence, tokenizer, stopWords, embeddings, topics))

val model = pipeline.fit(corpus)
model.stages.last.asInstanceOf[TopicModelingModel].getTopicInfo.show(false)
model.transform(corpus)
  .selectExpr("explode(topic) as topic")
  .select("topic.result", "topic.metadata")
  .show(false)
{%- endcapture -%}

{%- capture approach_api_link -%}
[TopicModelingApproach](/api/com/johnsnowlabs/nlp/annotators/topic/TopicModelingApproach)
{%- endcapture -%}

{%- capture approach_python_api_link -%}
[TopicModelingApproach](/api/python/reference/autosummary/sparknlp/annotator/topic/topic_modeling/index.html#sparknlp.annotator.topic.topic_modeling.TopicModelingApproach)
{%- endcapture -%}

{%- capture approach_source_link -%}
[TopicModelingApproach](https://github.com/JohnSnowLabs/spark-nlp/tree/master/src/main/scala/com/johnsnowlabs/nlp/annotators/topic/TopicModelingApproach.scala)
{%- endcapture -%}


{% include templates/approach_model_template.md
title=title
model_description=model_description
model_input_anno=model_input_anno
model_output_anno=model_output_anno
model_python_example=model_python_example
model_scala_example=model_scala_example
model_api_link=model_api_link
model_python_api_link=model_python_api_link
model_source_link=model_source_link
approach_description=approach_description
approach_input_anno=approach_input_anno
approach_output_anno=approach_output_anno
approach_python_example=approach_python_example
approach_scala_example=approach_scala_example
approach_api_link=approach_api_link
approach_python_api_link=approach_python_api_link
approach_source_link=approach_source_link
%}
