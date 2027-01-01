#  Copyright 2017-2024 John Snow Labs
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
import unittest

import pytest

from sparknlp.annotator import *
from sparknlp.base import *
from test.util import SparkSessionForTest


def _scratch():
    # Same SPARKNLP_SPEAKER_DIARIZER_TEST_SCRATCH / $scratch/models/... layout as
    # SpeakerDiarizerTestFixtures (Scala) - one fixture setup for both languages.
    return os.environ["SPARKNLP_SPEAKER_DIARIZER_TEST_SCRATCH"]


def _pkg_path():
    return os.path.join(_scratch(), "models", "spark_nlp_pkg")


def _read_floats(name):
    path = os.path.join(_scratch(), "models", "testdata", "%s_floats.txt" % name)
    with open(path) as f:
        return [float(line) for line in f if line.strip()]


@pytest.mark.slow
class SpeakerDiarizerTestSetUp(unittest.TestCase):
    def setUp(self):
        self.audio_assembler = AudioAssembler() \
            .setInputCol("audio_content") \
            .setOutputCol("audio_assembler")

        self.diarizer = SpeakerDiarizer \
            .loadSavedModel(_pkg_path(), SparkSessionForTest.spark) \
            .setInputCols("audio_assembler") \
            .setOutputCol("speakers") \
            .setMinDurationOn(0.3)

        self.pipeline = Pipeline(stages=[self.audio_assembler, self.diarizer])


@pytest.mark.slow
class SpeakerDiarizerTestSpec(SpeakerDiarizerTestSetUp, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.data = SparkSessionForTest.spark \
            .createDataFrame([[_read_floats("three_speakers")]]) \
            .toDF("audio_content")

    def runTest(self):
        result_df = self.pipeline.fit(self.data).transform(self.data)
        speakers = [row.result for row in
                    result_df.selectExpr("explode(speakers) as s").select("s.result").collect()]

        self.assertTrue(len(speakers) > 0)
        self.assertTrue(
            len(set(speakers)) >= 2,
            "expected >=2 distinct speakers from three_speakers, got %s" % set(speakers))

        # RTTM straight from a transform() row: one line per turn, same labels.
        turns = result_df.select("speakers").first().speakers
        rttm = SpeakerDiarizer.toRTTM(turns, "three_speakers")
        lines = rttm.split("\n")
        self.assertEqual(len(lines), len(turns))
        self.assertEqual([line.split()[7] for line in lines], [t.result for t in turns])


@pytest.mark.slow
class LightSpeakerDiarizerOneAudioTestSpec(SpeakerDiarizerTestSetUp, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.audio_data = _read_floats("single_speaker")
        seed_df = SparkSessionForTest.spark.createDataFrame([[self.audio_data]]).toDF("audio_content")
        self.model = self.pipeline.fit(seed_df)

    def runTest(self):
        light_pipeline = LightPipeline(self.model)
        annotations_result = light_pipeline.fullAnnotate(self.audio_data)

        self.assertEqual(len(annotations_result), 1)
        for result in annotations_result:
            self.assertTrue(len(result["audio_assembler"]) > 0)
            self.assertTrue(len(result["speakers"]) > 0)
            # Metadata used to come back as a raw Scala map for audio input, so none of
            # confidence / overlap / transcript could be read from Python.
            for speaker in result["speakers"]:
                self.assertTrue(0.0 <= float(speaker.metadata["confidence"]) <= 1.0)
                self.assertIn(speaker.metadata["overlap"], ("true", "false"))


@pytest.mark.slow
class LightSpeakerDiarizerTestSpec(SpeakerDiarizerTestSetUp, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.audio_data = _read_floats("single_speaker")
        seed_df = SparkSessionForTest.spark.createDataFrame([[self.audio_data]]).toDF("audio_content")
        self.model = self.pipeline.fit(seed_df)

    def runTest(self):
        light_pipeline = LightPipeline(self.model)
        audios = [self.audio_data, self.audio_data]
        annotations_result = light_pipeline.fullAnnotate(audios)

        self.assertEqual(len(annotations_result), 2)
        for result in annotations_result:
            self.assertTrue(len(result["audio_assembler"]) > 0)
            self.assertTrue(len(result["speakers"]) > 0)


@pytest.mark.slow
class SpeakerDiarizerStreamingStateTestSpec(unittest.TestCase):
    def setUp(self):
        self.audio_assembler = AudioAssembler() \
            .setInputCol("audio_content") \
            .setOutputCol("audio_assembler")
        self.data = SparkSessionForTest.spark \
            .createDataFrame([[_read_floats("single_speaker")]]) \
            .toDF("audio_content")

    def runTest(self):
        first_diarizer = SpeakerDiarizer.loadSavedModel(_pkg_path(), SparkSessionForTest.spark) \
            .setInputCols("audio_assembler").setOutputCol("speakers") \
            .setMinDurationOn(0.3).setPersistClusterState(True)
        first_result = Pipeline(stages=[self.audio_assembler, first_diarizer]) \
            .fit(self.data).transform(self.data)
        first_rows = first_result.selectExpr("explode(speakers) as s") \
            .select("s.result", "s.metadata").collect()
        self.assertTrue(len(first_rows) > 0)
        blob = first_rows[0].metadata["clusterStateSnapshot"]
        self.assertTrue(len(blob) > 0)
        label_from_first_call = first_rows[0].result

        second_diarizer = SpeakerDiarizer.loadSavedModel(_pkg_path(), SparkSessionForTest.spark) \
            .setInputCols("audio_assembler").setOutputCol("speakers") \
            .setMinDurationOn(0.3).setPriorStateCol("state")
        second_data = SparkSessionForTest.spark \
            .createDataFrame([[_read_floats("single_speaker"), blob]], ["audio_content", "state"])
        second_result = Pipeline(stages=[self.audio_assembler, second_diarizer]) \
            .fit(second_data).transform(second_data)
        second_rows = second_result.selectExpr("explode(speakers) as s").select("s.result").collect()

        self.assertTrue(len(second_rows) > 0)
        self.assertEqual(
            second_rows[0].result, label_from_first_call,
            "expected the same speaker label when continuing from the state column")


@pytest.mark.slow
class SpeakerDiarizerProfileSaveLoadTestSpec(SpeakerDiarizerTestSetUp, unittest.TestCase):
    def runTest(self):
        path = "./tmp_SpeakerDiarizer_profile_model"
        self.diarizer.useProfile("meeting").write().overwrite().save(path)
        loaded = SpeakerDiarizer.load(path)
        self.assertEqual(loaded.getOrDefault(loaded.minSpeakers), 2)
        self.assertEqual(loaded.getOrDefault(loaded.maxSpeakers), 12)


@pytest.mark.slow
class SpeakerDiarizerSaveLoadTestSpec(SpeakerDiarizerTestSetUp, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.data = SparkSessionForTest.spark \
            .createDataFrame([[_read_floats("single_speaker")]]) \
            .toDF("audio_content")

    def runTest(self):
        from pyspark.ml import PipelineModel

        model = self.pipeline.fit(self.data)
        save_path = "./tmp_SpeakerDiarizer_pipeline_model"
        model.write().overwrite().save(save_path)
        reloaded = PipelineModel.load(save_path)

        result = reloaded.transform(self.data)
        speakers = [row.result for row in
                    result.selectExpr("explode(speakers) as s").select("s.result").collect()]
        self.assertTrue(len(speakers) > 0)


@pytest.mark.fast
class SpeakerDiarizerParamsTestSpec(unittest.TestCase):
    """Param get/set/validation round-trips only - no model files, no fitting/transforming, so
    this runs in CI (unlike every other spec in this file, which needs real local ONNX exports).
    """

    def test_params_round_trip(self):
        d = SpeakerDiarizer()
        d.setWindowDuration(5.0)
        self.assertEqual(d.getOrDefault(d.windowDuration), 5.0)
        d.setClusteringThreshold(0.6)
        self.assertEqual(d.getOrDefault(d.clusteringThreshold), 0.6)
        d.setIncludeOverlappedSpeakers(True)
        self.assertTrue(d.getOrDefault(d.includeOverlappedSpeakers))
        d.setCrosstalkThreshold(20.0)
        self.assertEqual(d.getOrDefault(d.crosstalkThreshold), 20.0)
        d.setChannelMode("stereo")
        self.assertEqual(d.getOrDefault(d.channelMode), "stereo")
        d.setNumSpeakers(3)
        self.assertEqual(d.getOrDefault(d.numSpeakers), 3)
        d.setTranscribe(True)
        self.assertEqual(d.getOrDefault(d.transcribe), True)
        d.setPersistClusterState(True)
        self.assertEqual(d.getOrDefault(d.persistClusterState), True)

    def test_use_profile_sets_only_the_speaker_bounds(self):
        d = SpeakerDiarizer().useProfile("call_center")
        self.assertEqual(d.getOrDefault(d.minSpeakers), 1)
        self.assertEqual(d.getOrDefault(d.maxSpeakers), 2)
        self.assertEqual(d.getOrDefault(d.channelMode), "mono")
        self.assertEqual(d.getOrDefault(d.transcribe), False)

    def test_use_profile_never_overrides_a_value_set_by_hand(self):
        for d in (SpeakerDiarizer().setMaxSpeakers(4).useProfile("meeting"),
                  SpeakerDiarizer().useProfile("meeting").setMaxSpeakers(4)):
            self.assertEqual(d.getOrDefault(d.minSpeakers), 2)
            self.assertEqual(d.getOrDefault(d.maxSpeakers), 4)

    def test_defaults_and_profiles_match_scala(self):
        # Python keeps its own copy of the defaults and of useProfile, so they can drift from
        # the Scala class. Compare every param both sides have, before and after each profile.
        def mismatches(py, java):
            out = []
            for p in py.params:
                if not java.hasParam(p.name) or not py.isDefined(p):
                    continue
                java_param = java.getParam(p.name)
                if not java.isDefined(java_param):
                    out.append("%s: only defined in Python" % p.name)
                    continue
                py_value, java_value = py.getOrDefault(p), java.getOrDefault(java_param)
                if isinstance(py_value, float):
                    same = abs(py_value - java_value) < 1e-6
                else:
                    same = py_value == java_value
                if not same:
                    out.append("%s: python=%r scala=%r" % (p.name, py_value, java_value))
            return out

        self.assertEqual(mismatches(SpeakerDiarizer(), SpeakerDiarizer()._java_obj), [])
        for profile in ["call_center", "meeting", "podcast"]:
            py = SpeakerDiarizer().useProfile(profile)
            java = SpeakerDiarizer()._java_obj.useProfile(profile)
            self.assertEqual(mismatches(py, java), [], profile)

    def test_to_rttm_writes_what_the_scala_parser_reads(self):
        from sparknlp.annotation import Annotation
        turns = [Annotation("speaker", 0, 6286, "SPEAKER_00", {"confidence": "0.9644"}, []),
                 Annotation("speaker", 7335, 11354, "SPEAKER_01", {}, [])]
        rttm = SpeakerDiarizer.toRTTM(turns, "rec_1")
        failed = Annotation("speaker", 6286, 7335, "UNKNOWN", {"error": "embedding_failed"}, [])
        self.assertEqual(SpeakerDiarizer.toRTTM(turns + [failed], "rec_1"), rttm)
        self.assertEqual(rttm,
                         "SPEAKER rec_1 1 0.000 6.286 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
                         "SPEAKER rec_1 1 7.335 4.019 <NA> <NA> SPEAKER_01 <NA> <NA>")
        # Same format as the Scala RTTMExporter: its parser reads the Python output back.
        jvm = SparkSessionForTest.spark._jvm
        parsed = jvm.com.johnsnowlabs.ml.ai.util.Diarization.RTTMExporter.fromRTTM(rttm)
        self.assertEqual(parsed.length(), 2)
        second = parsed.apply(1)
        self.assertEqual((second.uri(), second.tbegSeconds(), second.tdurSeconds(), second.speaker()),
                         ("rec_1", 7.335, 4.019, "SPEAKER_01"))

    def test_to_rttm_rejects_a_uri_with_whitespace(self):
        with self.assertRaises(ValueError):
            SpeakerDiarizer.toRTTM([], "my recording")

    def test_use_profile_rejects_unknown_name(self):
        d = SpeakerDiarizer()
        with self.assertRaises(ValueError):
            d.useProfile("bogus")

    def test_set_asr_language_validates_format(self):
        d = SpeakerDiarizer()
        with self.assertRaises(ValueError):
            d.setAsrLanguage("english")
        for language in ("<|en|>", "<|haw|>"):
            d.setAsrLanguage(language)
            self.assertEqual(d.getOrDefault(d.asrLanguage), language)

    def test_set_channel_mode_validates_value(self):
        d = SpeakerDiarizer()
        with self.assertRaises(ValueError):
            d.setChannelMode("quad")
        d.setChannelMode("stereo")
        self.assertEqual(d.getOrDefault(d.channelMode), "stereo")

    def test_set_asr_task_validates_value(self):
        d = SpeakerDiarizer()
        with self.assertRaises(ValueError):
            d.setAsrTask("<|summarize|>")
        d.setAsrTask("<|translate|>")
        self.assertEqual(d.getOrDefault(d.asrTask), "<|translate|>")
