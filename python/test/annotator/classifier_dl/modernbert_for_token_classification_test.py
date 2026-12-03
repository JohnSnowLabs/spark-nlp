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
import json
import os
import unittest

import pytest
from pyspark.sql.functions import col
from pyspark.sql.types import ArrayType, IntegerType, MapType, StringType, StructField, StructType, \
    FloatType

from sparknlp.annotator import *
from sparknlp.base import *
from test.util import SparkContextForTest

# Folder of a ModernBERT token classifier exported for loadSavedModel (model.onnx and
# assets/tokenizer.json, assets/labels.txt)
MODEL_PATH = os.environ.get("MODERNBERT_TOKEN_CLASSIFIER_PATH")
# Reference of the HuggingFace implementation, see ModernBertForTokenClassificationTestSpec.scala
GOLDEN_PATH = os.environ.get("MODERNBERT_TOKEN_CLASSIFIER_GOLDEN")


@pytest.mark.fast
class ModernBertForTokenClassificationParamsTestSpec(unittest.TestCase):
    """Needs no model: defaults, setters and annotator types of the wrapper."""

    def setUp(self):
        self.spark = SparkContextForTest.spark

    def test_defaults_and_setters(self):
        token_classifier = ModernBertForTokenClassification()
        self.assertEqual(token_classifier.getMaxSentenceLength(), 512)
        self.assertEqual(token_classifier.getBatchSize(), 8)
        self.assertTrue(token_classifier.getCaseSensitive())
        self.assertEqual(token_classifier.inputAnnotatorTypes, [AnnotatorType.DOCUMENT, AnnotatorType.TOKEN])
        self.assertEqual(token_classifier.outputAnnotatorType, AnnotatorType.NAMED_ENTITY)

        token_classifier.setMaxSentenceLength(128).setBatchSize(2).setCaseSensitive(False) \
            .setInputCols(["document", "token"]).setOutputCol("ner")
        self.assertEqual(token_classifier.getMaxSentenceLength(), 128)
        self.assertEqual(token_classifier.getBatchSize(), 2)
        self.assertFalse(token_classifier.getCaseSensitive())
        self.assertEqual(token_classifier.getInputCols(), ["document", "token"])
        self.assertEqual(token_classifier.getOutputCol(), "ner")


@pytest.mark.slow
@unittest.skipIf(MODEL_PATH is None, "MODERNBERT_TOKEN_CLASSIFIER_PATH is not set")
class ModernBertForTokenClassificationTestSpec(unittest.TestCase):
    def setUp(self):
        self.spark = SparkContextForTest.spark
        self.data = self.spark.read.option("header", "true") \
            .csv(path="file:///" + os.getcwd() + "/../src/test/resources/embeddings/sentence_embeddings.csv")

        self.tested_annotator = ModernBertForTokenClassification.loadSavedModel(MODEL_PATH, self.spark) \
            .setInputCols(["document", "token"]) \
            .setOutputCol("ner")

    def test_run(self):
        document_assembler = DocumentAssembler() \
            .setInputCol("text") \
            .setOutputCol("document")

        tokenizer = Tokenizer().setInputCols("document").setOutputCol("token")

        token_classifier = self.tested_annotator

        pipeline = Pipeline(stages=[
            document_assembler,
            tokenizer,
            token_classifier
        ])

        model = pipeline.fit(self.data)
        model.transform(self.data).show()

    def test_max_sentence_length_without_room_for_a_word_piece_is_rejected(self):
        document_assembler = DocumentAssembler() \
            .setInputCol("text") \
            .setOutputCol("document")
        tokenizer = Tokenizer().setInputCols("document").setOutputCol("token")
        data = tokenizer.fit(self.data).transform(document_assembler.transform(self.data))

        # [CLS] and [SEP] are part of the sequence; the value is checked when it reaches the JVM
        token_classifier = self.tested_annotator.setMaxSentenceLength(2)
        with self.assertRaises(Exception) as error:
            token_classifier.transform(data).collect()
        self.assertIn("maxSentenceLength", str(error.exception))

        token_classifier.setMaxSentenceLength(3)
        self.assertGreater(token_classifier.transform(data).count(), 0)

    def test_openvino_predicts_the_same_tags(self):
        document_assembler = DocumentAssembler() \
            .setInputCol("text") \
            .setOutputCol("document")
        tokenizer = Tokenizer().setInputCols("document").setOutputCol("token")
        data = tokenizer.fit(self.data).transform(document_assembler.transform(self.data))

        openvino_classifier = ModernBertForTokenClassification.loadSavedModel(MODEL_PATH, self.spark, True) \
            .setInputCols(["document", "token"]) \
            .setOutputCol("ner")
        self.assertEqual(openvino_classifier.getEngine(), "openvino")

        expected = [list(row[0]) for row in self.tested_annotator.transform(data).select("ner.result").collect()]
        predicted = [list(row[0]) for row in openvino_classifier.transform(data).select("ner.result").collect()]
        self.assertGreater(sum(len(tags) for tags in expected), 0)
        self.assertEqual(predicted, expected)

    @unittest.skipIf(GOLDEN_PATH is None, "MODERNBERT_TOKEN_CLASSIFIER_GOLDEN is not set")
    def test_saved_model_predicts_reference_tags(self):
        notes = []
        with open(GOLDEN_PATH, encoding="utf-8") as golden:
            for line in golden:
                note = json.loads(line)
                # the annotator does not split long inputs, compare notes with a single window
                if len(note["windows"]) == 1 and len(note["words"]) > 0:
                    notes.append(note)
                if len(notes) == 5:
                    break
        self.assertEqual(len(notes), 5)

        self.tested_annotator.write().overwrite().save("./tmp_modernbertfortoken_model")
        loaded = ModernBertForTokenClassification.load("./tmp_modernbertfortoken_model") \
            .setInputCols(["document", "token"]) \
            .setOutputCol("ner")
        self.assertEqual(loaded.getMaxSentenceLength(), 512)
        self.assertEqual(sorted(loaded.getClasses()), sorted(self.tested_annotator.getClasses()))

        # token column holding exactly the words of the reference (offsets in UTF-16 units)
        annotation = StructType([
            StructField("annotatorType", StringType()),
            StructField("begin", IntegerType(), False),
            StructField("end", IntegerType(), False),
            StructField("result", StringType()),
            StructField("metadata", MapType(StringType(), StringType())),
            StructField("embeddings", ArrayType(FloatType(), False))])
        schema = StructType([
            StructField("id", StringType()),
            StructField("text", StringType()),
            StructField("token", ArrayType(annotation))])
        rows = [(note["id"], note["text"],
                 [("token", word["s16"], word["e16"] - 1, word["w"], {"sentence": "0"}, [])
                  for word in note["words"]]) for note in notes]
        data = self.spark.createDataFrame(rows, schema) \
            .withColumn("token", col("token").alias("token", metadata={"annotatorType": "token"}))

        document_assembler = DocumentAssembler() \
            .setInputCol("text") \
            .setOutputCol("document")

        result = loaded.transform(document_assembler.transform(data)).select("id", "ner.result").collect()
        predicted = {row[0]: list(row[1]) for row in result}

        for note in notes:
            self.assertEqual(predicted[note["id"]], [word["tag"] for word in note["words"]], note["id"])
