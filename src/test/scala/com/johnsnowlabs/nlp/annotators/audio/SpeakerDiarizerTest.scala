package com.johnsnowlabs.nlp.annotators.audio

import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{Annotation, AnnotationAudio, AnnotatorType, AudioAssembler}
import com.johnsnowlabs.tags.SlowTest
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.param.ParamMap
import org.scalatest.flatspec.AnyFlatSpec

class SpeakerDiarizerTest extends AnyFlatSpec with SpeakerDiarizerTestFixtures {

  "windowDuration" should "still correctly separate speakers with a shorter window (5s vs default 10s)" taggedAs SlowTest in {
    val d = freshDiarizer().setWindowDuration(5.0f).setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val result = run(d, audio("three_speakers"))
    assert(result.nonEmpty, "expected at least one turn")
    assert(
      speakers(result).distinct.length >= 2,
      s"expected >=2 speakers, got ${speakers(result)}")
  }

  "onsetThreshold" should "detect at least as much speech at a low threshold as at a high one" taggedAs SlowTest in {
    val low = freshDiarizer().setOnsetThreshold(0.2f).setOffsetThreshold(0.2f)
    val high = freshDiarizer().setOnsetThreshold(0.8f).setOffsetThreshold(0.8f)
    val lowResult = run(low, audio("synthetic_2speaker"))
    val highResult = run(high, audio("synthetic_2speaker"))
    val lowTotalMs = lowResult.map(a => a.end - a.begin).sum
    val highTotalMs = highResult.map(a => a.end - a.begin).sum
    assert(
      lowTotalMs >= highTotalMs,
      s"low threshold detected less speech ($lowTotalMs ms) than high threshold ($highTotalMs ms)")
  }

  "minDurationOn" should "filter out short turns when set high" taggedAs SlowTest in {
    val permissive = freshDiarizer().setMinDurationOn(0.0f)
    val strict = freshDiarizer().setMinDurationOn(3.0f)
    val permissiveResult = run(permissive, audio("synthetic_2speaker"))
    val strictResult = run(strict, audio("synthetic_2speaker"))
    assert(
      strictResult.length <= permissiveResult.length,
      s"strict minDurationOn produced more turns (${strictResult.length}) than permissive (${permissiveResult.length})")
    strictResult.foreach(a =>
      assert((a.end - a.begin) >= 3000 - 50, s"turn shorter than 3s survived: $a"))
  }

  "minDurationOff" should "merge turns separated by a gap shorter than this" taggedAs SlowTest in {
    val noMerge = freshDiarizer().setMinDurationOff(0.0f).setMinDurationOn(0.1f)
    val forceMerge = freshDiarizer().setMinDurationOff(30.0f).setMinDurationOn(0.1f)
    val noMergeResult = run(noMerge, audio("synthetic_2speaker"))
    val forceMergeResult = run(forceMerge, audio("synthetic_2speaker"))
    assert(
      forceMergeResult.length <= noMergeResult.length,
      s"forcing a huge merge gap produced more turns (${forceMergeResult.length}) than no merging (${noMergeResult.length})")
  }

  "numSpeakers" should "force exactly 1 cluster when set to 1 on 3-speaker audio" taggedAs SlowTest in {
    val d = freshDiarizer().setNumSpeakers(1).setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val result = run(d, audio("three_speakers"))
    assert(result.nonEmpty)
    assert(
      speakers(result).distinct.length == 1,
      s"expected 1 speaker, got ${speakers(result).distinct}")
  }

  it should "force exactly 3 clusters when set to 3 on 3-speaker audio" taggedAs SlowTest in {
    val d = freshDiarizer().setNumSpeakers(3).setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val result = run(d, audio("three_speakers"))
    assert(
      speakers(result).distinct.length == 3,
      s"expected 3 speakers, got ${speakers(result).distinct}")
  }

  "minSpeakers/maxSpeakers" should "cap the number of distinct speakers on 4-speaker audio" taggedAs SlowTest in {
    val d = freshDiarizer()
      .setMinSpeakers(1)
      .setMaxSpeakers(2)
      .setClusteringThreshold(0.01f)
      .setMinDurationOn(0.3f)
      .setMinDurationOff(0.3f)
    val result = run(d, audio("four_speakers"))
    assert(
      speakers(result).distinct.length <= 2,
      s"expected <=2 speakers, got ${speakers(result).distinct}")
  }

  "clusteringThreshold" should "produce fewer or equal distinct speakers when looser than when stricter" taggedAs SlowTest in {
    val loose =
      freshDiarizer().setClusteringThreshold(0.95f).setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val strict =
      freshDiarizer().setClusteringThreshold(0.05f).setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val looseResult = run(loose, audio("four_speakers"))
    val strictResult = run(strict, audio("four_speakers"))
    assert(
      speakers(looseResult).distinct.length <= speakers(strictResult).distinct.length,
      s"loose=${speakers(looseResult).distinct.length} strict=${speakers(strictResult).distinct.length}")
  }

  "channelMode=stereo" should "assign one speaker per channel with no ML inference" taggedAs SlowTest in {
    val d = freshDiarizer().setChannelMode("stereo")
    val left = audio("stereo_left")
    val right = audio("stereo_right")
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, left, Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, right, Map.empty))
    val result = d.batchAnnotate(Seq(row)).head
    assert(
      result.length == 2,
      s"expected exactly 2 annotations (one per channel), got ${result.length}")
    assert(result.map(_.result).toSet == Set("SPEAKER_00", "SPEAKER_01"))
    assert(result.forall(_.metadata("confidence") == "1.0000"))
  }

  it should "reject an invalid channelMode value" taggedAs SlowTest in {
    assertThrows[IllegalArgumentException] {
      freshDiarizer().setChannelMode("quad")
    }
  }

  "channelMode=mono" should "reject more than one input column instead of silently threading state across them" taggedAs SlowTest in {
    val d = freshDiarizer()
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, audio("stereo_left"), Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, audio("stereo_right"), Map.empty))
    val ex = intercept[IllegalArgumentException] {
      d.batchAnnotate(Seq(row))
    }
    assert(
      ex.getMessage.contains("channelMode=mono requires exactly 1"),
      s"expected a clear channelMode/column-count error, got: ${ex.getMessage}")
  }

  "maxChunkDurationSeconds" should "keep the same speaker's label consistent across forced chunk boundaries" taggedAs SlowTest in {
    val d = freshDiarizer()
      .setMaxChunkDurationSeconds(6.0f)
      .setMinDurationOn(0.3f)
      .setMinDurationOff(0.3f)
    val result = run(d, audio("long_multi_chunk"))
    assert(result.nonEmpty)
    val distinctSpeakers = speakers(result).distinct
    assert(distinctSpeakers.length >= 3 && distinctSpeakers.length <= 8, s"got $distinctSpeakers")
  }

  "chunkOverlapSeconds" should "reduce chunk-boundary fragmentation of one continuous speaker turn" taggedAs SlowTest in {
    val withContext = freshDiarizer()
      .setMinDurationOn(0.3f)
      .setMaxChunkDurationSeconds(4.0f)
      .setChunkOverlapSeconds(2.0f)
    val withoutContext = freshDiarizer()
      .setMinDurationOn(0.3f)
      .setMaxChunkDurationSeconds(4.0f)
      .setChunkOverlapSeconds(0.0f)

    val withContextResult = run(withContext, audio("single_speaker"))
    val withoutContextResult = run(withoutContext, audio("single_speaker"))

    assert(speakers(withContextResult).distinct == Seq("SPEAKER_00"))
    assert(speakers(withoutContextResult).distinct == Seq("SPEAKER_00"))
    assert(
      withContextResult.length < withoutContextResult.length,
      s"expected real context to stitch boundary-split turns back together, got " +
        s"withContext=${withContextResult.length} withoutContext=${withoutContextResult.length}")
  }

  "setStreamingPriorState" should "carry cluster state via an explicit blob across two separate calls" taggedAs SlowTest in {
    val d1 = freshDiarizer().setMinDurationOn(0.3f).setPersistClusterState(true)
    val firstResult = run(d1, audio("single_speaker"))
    assert(firstResult.nonEmpty)
    val blob = firstResult.head.metadata("clusterStateSnapshot")
    assert(
      blob.nonEmpty,
      "expected a non-empty clusterStateSnapshot when persistClusterState=true")
    val labelFromFirstCall = firstResult.head.result

    val d2 = freshDiarizer().setMinDurationOn(0.3f).setStreamingPriorState(blob)
    val secondResult = run(d2, audio("single_speaker"))
    assert(secondResult.nonEmpty)
    assert(
      secondResult.head.result == labelFromFirstCall,
      s"expected same label via explicit state blob: first=$labelFromFirstCall second=${secondResult.head.result}")
  }

  it should "not crash or corrupt state when batchAnnotate races concurrently on the same instance" taggedAs SlowTest in {
    // Mirrors LightPipeline.fullAnnotate(audios)'s internal `.par.map`: concurrent batchAnnotate
    // calls on the same instance right after setStreamingPriorState.
    val seed = freshDiarizer().setMinDurationOn(0.3f).setPersistClusterState(true)
    val blob = run(seed, audio("single_speaker")).head.metadata("clusterStateSnapshot")

    val shared = freshDiarizer().setMinDurationOn(0.3f)
    shared.setStreamingPriorState(blob)

    val row = Array(AnnotationAudio(AnnotatorType.AUDIO, audio("single_speaker"), Map.empty))
    val results = (1 to 8).par.map(_ => shared.batchAnnotate(Seq(row)).head).toIndexedSeq

    assert(results.length == 8)
    results.foreach(r =>
      assert(
        r.nonEmpty,
        "every concurrent call must still produce output, not silently corrupt or drop it"))
  }

  "persistClusterState" should "leave clusterStateSnapshot out of metadata by default" taggedAs SlowTest in {
    val d = freshDiarizer().setMinDurationOn(0.3f)
    val result = run(d, audio("single_speaker"))
    assert(result.nonEmpty)
    assert(
      result.forall(!_.metadata.contains("clusterStateSnapshot")),
      "clusterStateSnapshot should be opt-in via persistClusterState, not attached by default")
  }

  "numSpeakers" should "NOT force a phantom split on the first call of an explicitly-continued session" taggedAs SlowTest in {
    val d1 = freshDiarizer().setMinDurationOn(0.3f).setPersistClusterState(true)
    val firstResult = run(d1, audio("single_speaker"))
    val blob = firstResult.head.metadata("clusterStateSnapshot")

    val d2 = freshDiarizer()
      .setMinDurationOn(0.3f)
      .setNumSpeakers(2)
      .setStreamingPriorState(blob)
    val result = run(d2, audio("single_speaker"))
    assert(
      speakers(result).distinct.length == 1,
      s"a continued session must not manufacture a second speaker out of noise before one has " +
        s"actually been heard, got ${speakers(result).distinct}")
  }

  "persistEmbeddings" should "leave every turn's embeddings empty by default" taggedAs SlowTest in {
    val d = freshDiarizer().setMinDurationOn(0.3f)
    val result = run(d, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(
      result.forall(_.embeddings.isEmpty),
      "a voice embedding is biometric data and should not be emitted unless explicitly opted in")
  }

  it should "populate every turn's embeddings when explicitly opted in" taggedAs SlowTest in {
    val d = freshDiarizer().setMinDurationOn(0.3f).setPersistEmbeddings(true)
    val result = run(d, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(result.forall(_.embeddings.nonEmpty))
  }

  "useProfile" should "set the documented call_center defaults" taggedAs SlowTest in {
    val d = freshDiarizer().useProfile("call_center")
    assert(d.getChannelMode == "stereo")
    assert(d.getTranscribe)
    assert(d.getMinSpeakers == 1)
    assert(d.getMaxSpeakers == 2)
  }

  it should "reject an unknown profile name" taggedAs SlowTest in {
    assertThrows[IllegalArgumentException] {
      freshDiarizer().useProfile("bogus_profile")
    }
  }

  "transcribe" should "leave metadata(\"transcript\") absent by default" taggedAs SlowTest in {
    val d = freshDiarizer().setMinDurationOn(0.3f)
    val result = run(d, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(
      result.forall(!_.metadata.contains("transcript")),
      "transcription should be opt-in via transcribe=true, not attached by default")
  }

  it should "produce real, non-empty transcribed text per turn when enabled with a bundled ASR model" taggedAs SlowTest in {
    val d = freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f)
    val result = run(d, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(
      result.forall(_.metadata.getOrElse("transcript", "").trim.nonEmpty),
      "expected every turn to have transcribed text in metadata(\"transcript\")")
    assert(
      speakers(result).forall(_.nonEmpty),
      "result must still carry the speaker label, not the transcript")
  }

  it should "leave metadata(\"transcript\") absent even with a bundled ASR model, when left false" taggedAs SlowTest in {
    val d = freshDiarizerWithAsr().setTranscribe(false).setMinDurationOn(0.3f)
    val result = run(d, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(result.forall(!_.metadata.contains("transcript")))
  }

  it should "produce transcript segments that round-trip through save/load" taggedAs SlowTest in {
    val d = freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f)
    val path = s"$scratch/models/save_test_with_asr"
    d.write.overwrite().save(path)
    val reloaded =
      SpeakerDiarizer.load(path).setInputCols("audio_assembler").setOutputCol("speakers")
    assert(reloaded.getTranscribe)
    val result = run(reloaded, audio("synthetic_2speaker"))
    assert(result.nonEmpty)
    assert(
      result.forall(_.metadata.getOrElse("transcript", "").trim.nonEmpty),
      "expected transcription to still work after save/load")
  }

  it should "throw rather than silently disable transcription when the saved ASR config is corrupted" taggedAs SlowTest in {
    val d = freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f)
    val path = s"$scratch/models/save_test_corrupted_asr_config"
    d.write.overwrite().save(path)

    // asrGenerationConfig is one of the Features (see SpeakerDiarizer.scala) that persist the
    // bundled ASR sub-model's config; Spark writes it as a SequenceFile under fields/<name>/.
    val partFile = new java.io.File(path, "fields/asrGenerationConfig/part-00000")
    assert(
      partFile.exists(),
      s"expected fields/asrGenerationConfig/part-00000 to exist at $path before corrupting it")
    val writer = new java.io.PrintWriter(partFile)
    try {
      writer.write("not a valid SequenceFile, corrupted on purpose")
    } finally writer.close()

    assertThrows[Exception] {
      SpeakerDiarizer.load(path)
    }
  }

  "setAsrTask/setAsrLanguage" should "reject a malformed value" taggedAs SlowTest in {
    assertThrows[IllegalArgumentException] {
      freshDiarizer().setAsrTask("bogus")
    }
    assertThrows[IllegalArgumentException] {
      freshDiarizer().setAsrLanguage("english")
    }
  }

  "repetitionPenalty" should "change greedy transcribed output on speech that verbatim-repeats itself" taggedAs SlowTest in {
    val clip = audio("single_speaker")
    val repeatedSpeech = clip ++ clip
    val baseline = run(
      freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f).setRepetitionPenalty(1.0),
      repeatedSpeech)
    val penalized = run(
      freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f).setRepetitionPenalty(1.8),
      repeatedSpeech)
    assert(transcripts(baseline).nonEmpty && transcripts(penalized).nonEmpty)
    assert(
      transcripts(baseline) != transcripts(penalized),
      "a strong repetition penalty should alter at least one word choice once the same " +
        "sentence genuinely repeats verbatim within one turn")
  }

  "copy" should "preserve a bundled ASR sub-model too, and respect a transcribe override" taggedAs SlowTest in {
    val original = freshDiarizerWithAsr().setTranscribe(true).setMinDurationOn(0.3f)
    val copied = original.copy(ParamMap(original.transcribe -> false))

    val originalResult = run(original, audio("synthetic_2speaker"))
    val copiedResult = run(copied, audio("synthetic_2speaker"))

    assert(
      speakers(originalResult) == speakers(copiedResult),
      "copy should preserve speaker identity")
    assert(
      transcripts(originalResult).nonEmpty,
      "original (transcribe=true) should have produced a transcript")
    assert(
      copiedResult.forall(!_.metadata.contains("transcript")),
      "copy overriding transcribe=false should produce no transcript")
  }

  "silence-only audio" should "produce no turns" taggedAs SlowTest in {
    val d = freshDiarizer()
    val result = run(d, audio("silence_only"))
    assert(result.isEmpty, s"expected empty output for silence, got $result")
  }

  "zero-length audio" should "produce empty output without erroring" taggedAs SlowTest in {
    val d = freshDiarizer()
    val result = run(d, Array.emptyFloatArray)
    assert(result.isEmpty)
  }

  "audio shorter than the segmentation window" should "not crash, even if it produces no turns" taggedAs SlowTest in {
    val d = freshDiarizer()
    run(d, audio("very_short"))
  }

  "SpeakerDiarizer" should "not crash on audio containing NaN and Infinity samples" taggedAs SlowTest in {
    val clean = audio("single_speaker")
    val corrupted = clean.zipWithIndex.map {
      case (_, i) if i % 5000 == 0 => Float.NaN
      case (_, i) if i % 7000 == 0 => Float.PositiveInfinity
      case (_, i) if i % 9000 == 0 => Float.NegativeInfinity
      case (v, _) => v
    }
    val d = freshDiarizer().setMinDurationOn(0.3f)
    val result = run(d, corrupted)
    assert(
      result.forall(a => a.begin >= 0 && a.end >= a.begin),
      "even on corrupted input, begin/end must stay non-negative and ordered")
  }

  "overlapping speech" should "flag at least one turn as overlap=true with a detected overlap class" taggedAs SlowTest in {
    val d = freshDiarizer().setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val result = run(d, audio("overlapping_speech"))
    assert(result.nonEmpty)
    val overlapTurns = result.filter(_.metadata("overlap") == "true")
    assert(overlapTurns.nonEmpty, "expected at least one turn flagged as overlapping")
    assert(
      overlapTurns.forall(_.metadata.contains("overlapClasses")),
      "every overlap-flagged turn should report which local speaker-slot pair the segmentation " +
        "model detected, not just a boolean flag")
  }

  "the same audio and params" should "produce byte-identical speaker labels across repeated runs" taggedAs SlowTest in {
    val d1 = freshDiarizer().setMinDurationOn(0.3f)
    val d2 = freshDiarizer().setMinDurationOn(0.3f)
    val r1 = run(d1, audio("three_speakers"))
    val r2 = run(d2, audio("three_speakers"))
    assert(speakers(r1) == speakers(r2), s"non-deterministic: $r1 vs $r2")
    assert(r1.map(a => (a.begin, a.end)) == r2.map(a => (a.begin, a.end)))
  }

  "a plain save/load round trip" should "produce identical output to the original model" taggedAs SlowTest in {
    val original = freshDiarizer().setMinDurationOn(0.3f)
    val path = s"$scratch/models/save_test_plain"
    original.write.overwrite().save(path)
    val reloaded =
      SpeakerDiarizer.load(path).setInputCols("audio_assembler").setOutputCol("speakers")

    val originalResult = run(original, audio("synthetic_2speaker"))
    val reloadedResult = run(reloaded, audio("synthetic_2speaker"))
    assert(speakers(originalResult) == speakers(reloadedResult))
    assert(originalResult.map(a => (a.begin, a.end)) == reloadedResult.map(a => (a.begin, a.end)))
  }

  "copy" should "preserve the loaded model, not just the params, so a copied instance can run inference directly" taggedAs SlowTest in {
    // Regression: reflection-based copy() builds a fresh instance via the uid-only constructor,
    // leaving `_model` as None - used to throw NoSuchElementException the moment the copy ran
    // inference.
    val original = freshDiarizer().setMinDurationOn(0.3f)
    val copied = original.copy(ParamMap(original.minDurationOn -> 5.0f))

    val originalResult = run(original, audio("synthetic_2speaker"))
    val copiedResult = run(copied, audio("synthetic_2speaker"))

    assert(originalResult.nonEmpty, "original should have produced turns")
    assert(
      copiedResult.length <= originalResult.length,
      "copy overriding minDurationOn to a stricter value should produce no more turns than the " +
        "original - proving the copy actually ran inference rather than throwing")
  }

  "batchAnnotate" should "process multiple independent recordings in one call identically to processing them separately" taggedAs SlowTest in {
    // Regression: batchAnnotate used to thread cluster state row-to-row unconditionally, even for
    // ordinary batches. Two unrelated recordings batched together must match what they'd produce
    // run separately.
    val optionsA = () => freshDiarizer().setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val clipA = audio("single_speaker")
    val clipB = audio("three_speakers")

    val batched = optionsA().batchAnnotate(
      Seq(
        Array(AnnotationAudio(AnnotatorType.AUDIO, clipA, Map.empty)),
        Array(AnnotationAudio(AnnotatorType.AUDIO, clipB, Map.empty))))
    assert(batched.length == 2, "expected one output list per input row")

    val separateA = run(optionsA(), clipA)
    val separateB = run(optionsA(), clipB)

    assert(
      speakers(batched(0)) == speakers(separateA),
      "row 0's speaker labels must not depend on what else was in the same batch call")
    assert(
      speakers(batched(1)) == speakers(separateB),
      "row 1's speaker labels must not depend on row 0 having been processed first in the same " +
        "batch call: unrelated rows must never leak cluster state into each other")
    assert(batched(0).map(a => (a.begin, a.end)) == separateA.map(a => (a.begin, a.end)))
    assert(batched(1).map(a => (a.begin, a.end)) == separateB.map(a => (a.begin, a.end)))
  }

  "SpeakerDiarizer" should "produce correct results through a real AudioAssembler -> Pipeline -> transform(df) flow" taggedAs SlowTest in {
    import spark.implicits._
    val audioAssembler: AudioAssembler = new AudioAssembler()
      .setInputCol("audio_content")
      .setOutputCol("audio_assembler")
    val diarizer = freshDiarizer().setMinDurationOn(0.3f)
    val pipeline = new Pipeline().setStages(Array(audioAssembler, diarizer))

    val df = Seq(audio("synthetic_2speaker")).toDF("audio_content")
    val transformed = pipeline.fit(df).transform(df)

    val perRow = Annotation.collect(transformed, "speakers")
    assert(perRow.length == 1, "expected exactly one output row for one input row")
    val annotations = perRow.head.toSeq
    assert(annotations.nonEmpty, "expected at least one detected turn")

    val pipelineSpeakers = annotations.map(_.result).distinct
    assert(
      pipelineSpeakers.length >= 2,
      s"expected >=2 distinct speakers from synthetic_2speaker.wav via the real pipeline, got $pipelineSpeakers")
  }

  "loadSavedModel" should "throw a clear error when pointed at a folder missing the ONNX files" taggedAs SlowTest in {
    val emptyDir = s"$scratch/models/empty_model_dir"
    new java.io.File(emptyDir).mkdirs()
    assertThrows[Exception] {
      SpeakerDiarizer.loadSavedModel(emptyDir, spark)
    }
  }

  it should "not NPE when asrModelPath is a raw null Option, as Py4J hands it when Python passes asr_model_path=None" taggedAs SlowTest in {
    // Regression: Python's loadSavedModel(..., asr_model_path=None) always sends 3 args; Py4J
    // picks the Option[String] overload but passes a raw null, not None.
    val d = SpeakerDiarizer.loadSavedModel(pkgPath, spark, null.asInstanceOf[Option[String]])
    d.setInputCols("audio_assembler").setOutputCol("speakers").setSamplingRate(16000)
    val result = run(d, audio("single_speaker"))
    assert(result.nonEmpty, "expected the model to load and run without an ASR sub-model bundled")
  }
}

/** Shared fixtures for the SpeakerDiarizer SlowTest spec above: a real loaded model + real test
  * audio.
  *
  * These specs are `@SlowTest`-tagged and need real ONNX model files on disk - nothing in this
  * repo downloads or builds them automatically. Before running `sbt "Slow/testOnly
  * com.johnsnowlabs.nlp.annotators.audio.SpeakerDiarizerTest"`, set
  * `SPARKNLP_SPEAKER_DIARIZER_TEST_SCRATCH` to a directory (`$scratch` below) laid out as:
  *
  * {{{
  * $scratch/models/spark_nlp_pkg/
  *   embedding_model.onnx
  *   segmentation_model.onnx
  * $scratch/models/whisper_pkg/               (only needed for the bundled-ASR tests)
  *   encoder_model.onnx
  *   decoder_model.onnx
  *   decoder_with_past_model.onnx
  *   assets/{config.json, generation_config.json, preprocessor_config.json, vocab.json, added_tokens.json}
  * $scratch/models/testdata/
  *   <fixture_name>_floats.txt   (whitespace-separated float samples, one file per `audio(name)` call below)
  * }}}
  *
  * `models/empty_model_dir` (an empty directory) and `models/save_test_plain` are also
  * read/written by individual tests below (the "missing ONNX files" and save/load specs) and
  * don't need to pre-exist beyond an empty `models/empty_model_dir`.
  */
trait SpeakerDiarizerTestFixtures extends ScratchAudioTestFixtures { this: AnyFlatSpec =>

  protected val pkgPath: String = s"$scratch/models/spark_nlp_pkg"
  protected val whisperPkgPath: String = s"$scratch/models/whisper_pkg"
  protected val spark = ResourceHelper.spark

  protected def freshDiarizer(): SpeakerDiarizer =
    SpeakerDiarizer
      .loadSavedModel(pkgPath, spark)
      .setInputCols("audio_assembler")
      .setOutputCol("speakers")
      .setSamplingRate(16000)

  /** A diarizer with a Whisper ASR sub-model bundled, so `setTranscribe(true)` actually produces
    * transcripts. `transcribe` still defaults to `false` even here - bundling the sub-model and
    * enabling it are two independent opt-ins.
    */
  protected def freshDiarizerWithAsr(): SpeakerDiarizer =
    SpeakerDiarizer
      .loadSavedModel(pkgPath, spark, asrModelPath = Some(whisperPkgPath))
      .setInputCols("audio_assembler")
      .setOutputCol("speakers")
      .setSamplingRate(16000)

  protected def run(diarizer: SpeakerDiarizer, samples: Array[Float]): Seq[Annotation] = {
    val row = Array(AnnotationAudio(AnnotatorType.AUDIO, samples, Map.empty))
    diarizer.batchAnnotate(Seq(row)).head
  }

  protected def speakers(anns: Seq[Annotation]): Seq[String] = anns.map(_.result)

  protected def transcripts(anns: Seq[Annotation]): String =
    anns.map(_.metadata.getOrElse("transcript", "")).mkString(" ")
}
