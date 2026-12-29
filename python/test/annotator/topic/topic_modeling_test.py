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
import os
import tempfile
import unittest

import pytest
from pyspark.ml import Pipeline, PipelineModel

from sparknlp.annotator import *
from sparknlp.base import *
from test.util import SparkSessionForTest


@pytest.mark.slow
class TopicModelingTestSpec(unittest.TestCase):
    def setUp(self):
        self.spark = SparkSessionForTest.spark
        sports = [
            "The striker scored a late goal to win the football match.",
            "Our team won the league after a tough season of matches.",
            "The goalkeeper saved a penalty in the final minute of the game.",
            "Fans cheered as the players lifted the championship trophy.",
            "The coach changed tactics at half time and the team scored twice.",
            "The basketball team lost the playoff game by three points.",
        ]
        cooking = [
            "Mix the flour, sugar and butter before you bake the cake.",
            "Preheat the oven and roast the vegetables with olive oil.",
            "Knead the dough for ten minutes and let the bread rise.",
            "Whisk the eggs and milk together to make fluffy pancakes.",
            "Bake the cookies until they are golden brown at the edges.",
            "Let the cake cool before you spread the chocolate frosting.",
        ]
        space = [
            "The rocket launched the satellite into orbit around the Earth.",
            "Astronauts on the space station repaired a solar panel.",
            "The telescope captured images of a distant galaxy.",
            "The probe flew past Jupiter and photographed its moons.",
            "The astronaut walked on the Moon during the Apollo mission.",
            "The space agency announced a crewed mission to the Moon.",
        ]
        rows = [(theme, text) for theme, texts in enumerate([sports, cooking, space]) for text in texts]
        self.train = self.spark.createDataFrame(rows, ["theme", "text"])
        self.mixed = self.spark.createDataFrame(
            [["The striker scored a late goal in the final match. Whisk the eggs and bake the cake."]],
            ["text"])

    def runTest(self):
        document_assembler = DocumentAssembler() \
            .setInputCol("text") \
            .setOutputCol("document")
        sentence = SentenceDetector() \
            .setInputCols(["document"]) \
            .setOutputCol("sentence")
        tokenizer = Tokenizer() \
            .setInputCols(["sentence"]) \
            .setOutputCol("token")
        stop_words = StopWordsCleaner() \
            .setInputCols(["token"]) \
            .setOutputCol("clean_token")
        embeddings = MiniLMEmbeddings.pretrained("minilm_l6_v2", "en") \
            .setInputCols(["sentence"]) \
            .setOutputCol("sentence_embeddings")
        topics = TopicModelingApproach() \
            .setInputCols(["sentence_embeddings", "clean_token"]) \
            .setOutputCol("topic") \
            .setNumTopics(3)

        pipeline = Pipeline(stages=[
            document_assembler, sentence, tokenizer, stop_words, embeddings, topics
        ]).fit(self.train)
        model = pipeline.stages[-1]
        info = model.getTopicInfo()
        info.show(truncate=False)
        self.assertEqual(info.count(), 3)

        theme_topics = pipeline.transform(self.train) \
            .selectExpr("theme", "explode(topic) as t") \
            .selectExpr("theme", "cast(t.metadata['topic'] as int) as topic") \
            .distinct() \
            .collect()
        self.assertEqual(len(theme_topics), 3)
        topic_of = {row.theme: row.topic for row in theme_topics}
        self.assertEqual(len(set(topic_of.values())), 3)

        chunks = pipeline.transform(self.mixed).select("topic").first()[0]
        self.assertEqual([int(a.metadata["topic"]) for a in chunks], [topic_of[0], topic_of[1]])

        path = os.path.join(tempfile.mkdtemp(), "topic_pipeline")
        pipeline.write().overwrite().save(path)
        loaded = PipelineModel.load(path)
        loaded.stages[-1].setOutputLevel("document")
        document = loaded.transform(self.mixed).select("topic").first()[0]
        self.assertEqual(len(document), 1)
        self.assertEqual(document[0].metadata["topic"], str(topic_of[0]))
