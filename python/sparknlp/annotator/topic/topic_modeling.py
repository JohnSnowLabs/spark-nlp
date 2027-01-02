#  Copyright 2017-2026 John Snow Labs
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
"""Contains classes for BERTopic-style topic modeling."""

from sparknlp.common import *
from pyspark import keyword_only
from pyspark.ml.param import TypeConverters, Params, Param


class HasTopicModelingParams:
    outlierThreshold = Param(Params._dummy(),
                             "outlierThreshold",
                             "Minimum cosine similarity to the closest topic, below which an "
                             "annotation gets topic -1",
                             typeConverter=TypeConverters.toFloat)

    outputLevel = Param(Params._dummy(),
                        "outputLevel",
                        "Output one topic per input embedding (chunk) or one topic mix per row "
                        "(document)",
                        typeConverter=TypeConverters.toString)

    def setOutlierThreshold(self, value):
        """Sets the minimum cosine similarity to the closest topic, by default 0.0.
        Annotations below it get the outlier topic ``-1``.

        Parameters
        ----------
        value : float
            Minimum cosine similarity, between -1.0 and 1.0
        """
        return self._set(outlierThreshold=value)

    def setOutputLevel(self, value):
        """Sets whether to output one topic per input embedding (``"chunk"``) or one topic
        mix per row (``"document"``), by default ``"chunk"``.

        Parameters
        ----------
        value : str
            ``"chunk"`` or ``"document"``
        """
        return self._set(outputLevel=value)


class TopicModelingApproach(AnnotatorApproach, HasTopicModelingParams):
    """Finds topics in a corpus and describes each one with its most
    representative words, in the style of BERTopic.

    Training works on the sentence embeddings of the corpus, so the
    granularity is decided by the pipeline: embed whole documents to get one
    topic per document, or split them first (for example with
    :class:`.DocumentTokenSplitter`) to get one topic per chunk. During
    ``fit()`` the embeddings are clustered with cosine k-means, every
    embedding is assigned to its most similar topic and the words of each
    topic are scored with class-based TF-IDF to give its keywords and label.

    Tokens are matched to the embedding they belong to by their character
    offsets. Stop words should be removed with a :class:`.StopWordsCleaner`
    before this annotator.

    For the produced model see :class:`.TopicModelingModel`.

    ======================================= ======================
    Input Annotation types                  Output Annotation type
    ======================================= ======================
    ``SENTENCE_EMBEDDINGS, TOKEN``          ``CATEGORY``
    ======================================= ======================

    Parameters
    ----------
    numTopics
        Number of topics to find, by default 20
    maxIter
        Maximum number of k-means iterations, by default 20
    topNWords
        Number of keywords kept per topic, by default 10
    caseSensitive
        Whether keywords are case sensitive, by default False
    randomSeed
        Random seed for k-means, by default 42
    outlierThreshold
        Minimum cosine similarity to the closest topic, below which an
        annotation gets topic -1, by default 0.0
    outputLevel
        ``"chunk"`` or ``"document"``, by default ``"chunk"``

    Examples
    --------
    >>> import sparknlp
    >>> from sparknlp.base import *
    >>> from sparknlp.annotator import *
    >>> from pyspark.ml import Pipeline
    >>> documentAssembler = DocumentAssembler() \\
    ...     .setInputCol("text") \\
    ...     .setOutputCol("document")
    >>> tokenizer = Tokenizer() \\
    ...     .setInputCols(["document"]) \\
    ...     .setOutputCol("token")
    >>> stopWords = StopWordsCleaner() \\
    ...     .setInputCols(["token"]) \\
    ...     .setOutputCol("clean_token")
    >>> embeddings = MiniLMEmbeddings.pretrained() \\
    ...     .setInputCols(["document"]) \\
    ...     .setOutputCol("sentence_embeddings")
    >>> topics = TopicModelingApproach() \\
    ...     .setInputCols(["sentence_embeddings", "clean_token"]) \\
    ...     .setOutputCol("topic") \\
    ...     .setNumTopics(20)
    >>> pipeline = Pipeline(stages=[
    ...     documentAssembler, tokenizer, stopWords, embeddings, topics])
    >>> model = pipeline.fit(corpus)
    >>> model.stages[-1].getTopicInfo().show(truncate=False)
    >>> model.transform(corpus).selectExpr("explode(topic) as topic").show(truncate=False)
    """

    inputAnnotatorTypes = [AnnotatorType.SENTENCE_EMBEDDINGS, AnnotatorType.TOKEN]

    outputAnnotatorType = AnnotatorType.CATEGORY

    numTopics = Param(Params._dummy(),
                      "numTopics",
                      "Number of topics to find",
                      typeConverter=TypeConverters.toInt)

    maxIter = Param(Params._dummy(),
                    "maxIter",
                    "Maximum number of k-means iterations",
                    typeConverter=TypeConverters.toInt)

    topNWords = Param(Params._dummy(),
                      "topNWords",
                      "Number of keywords kept per topic",
                      typeConverter=TypeConverters.toInt)

    caseSensitive = Param(Params._dummy(),
                          "caseSensitive",
                          "Whether keywords are case sensitive",
                          typeConverter=TypeConverters.toBoolean)

    randomSeed = Param(Params._dummy(),
                       "randomSeed",
                       "Random seed",
                       typeConverter=TypeConverters.toInt)

    def setNumTopics(self, value):
        """Sets the number of topics to find, by default 20.

        Parameters
        ----------
        value : int
            Number of topics
        """
        return self._set(numTopics=value)

    def setMaxIter(self, value):
        """Sets the maximum number of k-means iterations, by default 20.

        Parameters
        ----------
        value : int
            Maximum number of iterations
        """
        return self._set(maxIter=value)

    def setTopNWords(self, value):
        """Sets the number of keywords kept per topic, by default 10.

        Parameters
        ----------
        value : int
            Number of keywords
        """
        return self._set(topNWords=value)

    def setCaseSensitive(self, value):
        """Sets whether keywords are case sensitive, by default False.

        Parameters
        ----------
        value : bool
            Whether keywords are case sensitive
        """
        return self._set(caseSensitive=value)

    def setRandomSeed(self, value):
        """Sets the random seed for k-means, by default 42.

        Parameters
        ----------
        value : int
            Random seed
        """
        return self._set(randomSeed=value)

    @keyword_only
    def __init__(self):
        super(TopicModelingApproach, self).__init__(
            classname="com.johnsnowlabs.nlp.annotators.topic.TopicModelingApproach")
        self._setDefault(
            numTopics=20,
            maxIter=20,
            topNWords=10,
            caseSensitive=False,
            randomSeed=42,
            outlierThreshold=0.0,
            outputLevel="chunk"
        )

    def _create_model(self, java_model):
        return TopicModelingModel(java_model=java_model)


class TopicModelingModel(AnnotatorModel, HasTopicModelingParams):
    """Topic model trained by :class:`.TopicModelingApproach`.

    Every ``SENTENCE_EMBEDDINGS`` annotation with text and a finite, non-zero
    vector gets the topic whose average embedding is the most similar by
    cosine similarity. The output is a ``CATEGORY`` annotation with the topic
    label as its result and the ``topic`` id, its ``keywords`` and a ``score``
    in its metadata: the cosine similarity to the topic. With ``outputLevel`` set
    to ``"document"``, a single annotation per row holds the dominant topic,
    its ``score`` is the dominant topic's share of the row, and the share of
    every topic (weighted by the length of each chunk) is in its metadata.

    ======================================= ======================
    Input Annotation types                  Output Annotation type
    ======================================= ======================
    ``SENTENCE_EMBEDDINGS, TOKEN``          ``CATEGORY``
    ======================================= ======================

    Parameters
    ----------
    outlierThreshold
        Minimum cosine similarity to the closest topic, below which an
        annotation gets topic -1, by default 0.0
    outputLevel
        ``"chunk"`` or ``"document"``, by default ``"chunk"``

    Examples
    --------
    >>> from sparknlp.annotator import TopicModelingModel
    >>> topics = TopicModelingModel.load("/tmp/topic_model") \\
    ...     .setInputCols(["sentence_embeddings", "clean_token"]) \\
    ...     .setOutputCol("topic") \\
    ...     .setOutputLevel("document")
    >>> topics.getTopicInfo().show(truncate=False)
    """

    name = "TopicModelingModel"

    inputAnnotatorTypes = [AnnotatorType.SENTENCE_EMBEDDINGS, AnnotatorType.TOKEN]

    outputAnnotatorType = AnnotatorType.CATEGORY

    def __init__(self, classname="com.johnsnowlabs.nlp.annotators.topic.TopicModelingModel",
                 java_model=None):
        super(TopicModelingModel, self).__init__(
            classname=classname,
            java_model=java_model
        )
        self._setDefault(
            outlierThreshold=0.0,
            outputLevel="chunk"
        )

    def getTopicInfo(self):
        """Returns one row per topic with its id, number of annotations seen
        during training, label, keywords and their c-TF-IDF scores. Topic -1
        holds the outliers.

        Returns
        -------
        :class:`pyspark.sql.DataFrame`
            Columns ``topic``, ``size``, ``label``, ``keywords`` and ``scores``
        """
        return self._call_java("getTopicInfo")
