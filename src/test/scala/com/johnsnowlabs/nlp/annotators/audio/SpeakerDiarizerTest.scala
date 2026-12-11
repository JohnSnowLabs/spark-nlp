package com.johnsnowlabs.nlp.annotators.audio

import com.johnsnowlabs.ml.ai.util.Diarization.{RTTMExporter, RTTMSegment}
import com.johnsnowlabs.nlp.pretrained.PythonResourceDownloader
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{Annotation, AnnotationAudio, AnnotatorType, AudioAssembler}
import com.johnsnowlabs.tags.{FastTest, SlowTest}
import org.apache.spark.ml.{Pipeline, PipelineModel}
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

  it should "also hold for turns cut at a speaker change with no pause" taggedAs SlowTest in {
    // It used to filter speech regions before they were cut at speaker changes, so a cut could
    // still leave a shorter turn in the output.
    val result = run(freshDiarizer().setMinDurationOn(1.0f), audio("four_speakers_gap0"))
    assert(result.nonEmpty)
    result.foreach(a => assert(a.end - a.begin >= 999, s"turn shorter than 1s survived: $a"))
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

  "channelMode=stereo" should "give each channel's speech its own turns, labelled after the channel" taggedAs SlowTest in {
    // A call with each party on their own channel: voice A of synthetic_2speaker on the left,
    // voice B on the right, silence on a channel while the other party talks. Each channel used
    // to come back as one turn spanning the whole call.
    val mixed = audio("synthetic_2speaker")
    val ref = reference("synthetic_2speaker")
    def channel(speaker: String): Array[Float] = {
      val out = new Array[Float](mixed.length)
      ref.filter(_.speaker == speaker).foreach { s =>
        val (b, e) =
          ((s.tbegSeconds * 16000).toInt, math.min(mixed.length, (s.tendSeconds * 16000).toInt))
        System.arraycopy(mixed, b, out, b, e - b)
      }
      out
    }
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, channel("GT_A"), Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, channel("GT_B"), Map.empty))
    val result = freshDiarizer().setChannelMode("stereo").batchAnnotate(Seq(row)).head

    assert(result.map(a => (a.begin, a.end)) == result.map(a => (a.begin, a.end)).sorted)
    Seq("GT_A" -> "SPEAKER_00", "GT_B" -> "SPEAKER_01").zipWithIndex.foreach {
      case ((speaker, label), idx) =>
        val turns = result.filter(_.result == label)
        assert(
          turns.length >= 3,
          s"$label: ${labelled(turns)}"
        ) // a pause inside an utterance may split it
        assert(turns.forall(_.metadata("channel") == idx.toString))
        assert(turns.forall(_.metadata("confidence") == "1.0000"))
        assert(der(ref.filter(_.speaker == speaker), turns).total <= totalDerBudget)
    }
    assert(result.forall(_.metadata("overlap") == "false"), "the parties never talk at once")
  }

  it should "flag a turn as overlap when the other channel talks at the same time" taggedAs SlowTest in {
    val speech = audio("single_speaker")
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, speech, Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, speech.reverse, Map.empty))
    val result = freshDiarizer().setChannelMode("stereo").batchAnnotate(Seq(row)).head
    assert(result.exists(_.metadata("overlap") == "true"), labelled(result))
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

  "chunkOverlapSeconds" should "not fragment a speaker's turns at forced chunk boundaries" taggedAs SlowTest in {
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
    // single_speaker.reference.rttm has 3 turns; forced 4s chunk boundaries must not add any.
    assert(
      withContextResult.length == 3 && withoutContextResult.length == 3,
      s"expected chunk boundaries not to fragment turns, got " +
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

  it should "give every concurrent batchAnnotate call on the same instance the same state" taggedAs SlowTest in {
    // Mirrors LightPipeline.fullAnnotate(audios)'s internal `.par.map`. The state used to be
    // cleared by whichever call read it first, so the other calls silently started from scratch.
    val shared = freshDiarizer().setStreamingPriorState(stateFromVoiceB())
    val row = Array(AnnotationAudio(AnnotatorType.AUDIO, audio("three_speakers"), Map.empty))
    // First call on this thread: it reads the model broadcast, which sbt's test classloader can
    // fail to decompress from a parallel-collection worker thread.
    val expected = labelled(run(shared, audio("three_speakers")))
    val results = (1 to 8).par.map(_ => shared.batchAnnotate(Seq(row)).head).toIndexedSeq
    results.foreach(r => assert(labelled(r) == expected))
  }

  it should "keep a voice from the earlier call on its earlier label, even when a new voice speaks first" taggedAs SlowTest in {
    // three_speakers: voice A from 0s, voice B from 7s. The earlier call only heard B, so B must
    // keep that call's label and A must get a new one. Without the state, A would be SPEAKER_00.
    val result =
      run(freshDiarizer().setStreamingPriorState(stateFromVoiceB()), audio("three_speakers"))
    assert(labelAt(result, 11.0).contains(voiceBLabel), labelled(result))
    assert(labelAt(result, 3.0).exists(_ != voiceBLabel), labelled(result))
  }

  it should "apply to every batch in a partition, not only the first" taggedAs SlowTest in {
    import spark.implicits._
    val d = freshDiarizer().setBatchSize(1).setStreamingPriorState(stateFromVoiceB())
    val expected = labelled(run(d, audio("three_speakers")))
    val df = Seq.fill(3)(audio("three_speakers")).toDF("audio_content").coalesce(1)
    val perRow = Annotation.collect(
      new Pipeline().setStages(Array(assembler, d)).fit(df).transform(df),
      "speakers")
    assert(perRow.length == 3)
    perRow.foreach(row => assert(labelled(row.toSeq) == expected))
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

  "audio with a few NaN and Infinity samples" should "diarize the same as the clean audio" taggedAs SlowTest in {
    // A handful of bad samples used to spread through the model windows and turn the whole
    // recording into one turn with no usable voiceprint.
    val clean = audio("synthetic_2speaker")
    val corrupted = clean.clone()
    (0 until corrupted.length by 3000).foreach(i => corrupted(i) = Float.NaN)
    corrupted(5000) = Float.PositiveInfinity
    val d = freshDiarizer()
    val cleanResult = run(d, clean)
    val result = run(d, corrupted)
    assert(!result.exists(_.result == "UNKNOWN"), labelled(result))
    assert(speakers(result).distinct == speakers(cleanResult).distinct, labelled(result))
    assert(der(reference("synthetic_2speaker"), result).total <= totalDerBudget)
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

  "loading the same saved folder again" should "reuse the loaded model, and re-read it once the folder is overwritten" taggedAs SlowTest in {
    // Each load used to allocate new ONNX sessions that were never closed, so repeated loads ran
    // the GPU out of memory. The folder name has a space, which save and load used to reject.
    val path =
      java.nio.file.Files.createTempDirectory("diarizer saved ").resolve("model").toString
    val original = freshDiarizer()
    original.write.overwrite().save(path)
    val first = SpeakerDiarizer.load(path)
    val second = SpeakerDiarizer.load(path).setMinDurationOn(5.0f)
    assert(first.getModelIfNotSet eq second.getModelIfNotSet)
    assert(first.getMinDurationOn != second.getMinDurationOn, "params must stay per instance")

    original.write.overwrite().save(path)
    val afterOverwrite = SpeakerDiarizer.load(path)
    assert(!(afterOverwrite.getModelIfNotSet eq first.getModelIfNotSet))
    val result =
      run(
        afterOverwrite.setInputCols("audio_assembler").setOutputCol("speakers"),
        audio("synthetic_2speaker"))
    assert(result.nonEmpty)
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

  "SpeakerDiarizer" should "stay within its DER budget on every fixture with reference labels" taggedAs SlowTest in {
    // Frame-level DER, no collar, default settings. The reference turns include about 0.3s of
    // room tone on each side that the model rightly leaves out, which is most of the total DER,
    // so confusion (speech given to the wrong voice) gets its own, much tighter budget. The gap0
    // fixtures switch speakers with no pause in between.
    val d = freshDiarizer()
    derFixtures.foreach { name =>
      assertDerWithinBudget(name, der(reference(name), run(d, audio(name))))
    }
  }

  "audio longer than the default 300s chunk" should "keep every voice on one label across chunk boundaries" taggedAs SlowTest in {
    val once = audio("long_multi_chunk")
    val seconds = once.length / 16000.0
    val result = run(freshDiarizer(), once ++ once ++ once) // about 8.4 minutes, two boundaries
    val ref = (0 until 3).flatMap(k =>
      reference("long_multi_chunk").map(s => s.copy(tbegSeconds = s.tbegSeconds + k * seconds)))
    assert(
      speakers(result).distinct.length == ref.map(_.speaker).distinct.length,
      speakers(result).distinct)
    assertDerWithinBudget("long_multi_chunk x3", der(ref, result))
  }

  "noise or music with no speech" should "not produce more than one speaker" taggedAs SlowTest in {
    val n = 30 * 16000
    val random = new scala.util.Random(7)
    val noise = Array.fill(n)((random.nextGaussian() * 0.05).toFloat)
    val chord = Array.tabulate(n) { i =>
      val t = i / 16000.0
      Seq(440.0, 554.37, 659.25).map(f => math.sin(2 * math.Pi * f * t)).sum.toFloat * 0.07f
    }
    val d = freshDiarizer()
    Seq("white noise" -> noise, "a sustained chord" -> chord).foreach { case (name, samples) =>
      val result = run(d, samples)
      println(s"$name: ${labelled(result)}")
      assert(speakers(result).distinct.length <= 1, s"$name produced ${labelled(result)}")
    }
  }

  "a PipelineModel containing the diarizer" should "give the same output after saving to and loading from a folder with a space" taggedAs SlowTest in {
    import spark.implicits._
    val df = Seq(audio("synthetic_2speaker")).toDF("audio_content")
    val model = new Pipeline().setStages(Array(assembler, freshDiarizer())).fit(df)
    val path =
      java.nio.file.Files.createTempDirectory("diarizer pipeline ").resolve("pipeline").toString
    model.write.overwrite().save(path)
    val before = Annotation.collect(model.transform(df), "speakers").head.toSeq
    val after = Annotation.collect(PipelineModel.load(path).transform(df), "speakers").head.toSeq
    assert(before.nonEmpty)
    assert(labelled(after) == labelled(before))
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

  protected lazy val pkgPath: String = s"$scratch/models/spark_nlp_pkg"
  protected lazy val whisperPkgPath: String = s"$scratch/models/whisper_pkg"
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

  protected def assembler: AudioAssembler =
    new AudioAssembler().setInputCol("audio_content").setOutputCol("audio_assembler")

  protected def labelled(anns: Seq[Annotation]): Seq[(String, Int, Int)] =
    anns.map(a => (a.result, a.begin, a.end))

  protected def labelAt(anns: Seq[Annotation], seconds: Double): Option[String] =
    anns.find(a => a.begin <= seconds * 1000 && a.end >= seconds * 1000).map(_.result)

  /** Label voice B gets when it is the only voice heard (three_speakers, 7s to 16s). */
  protected val voiceBLabel = "SPEAKER_00"

  /** Cluster state after a call that only heard voice B of three_speakers. */
  protected def stateFromVoiceB(): String = {
    val voiceB = audio("three_speakers").slice(7 * 16000, 16 * 16000)
    val result = run(freshDiarizer().setPersistClusterState(true), voiceB)
    assert(speakers(result).distinct == Seq(voiceBLabel), labelled(result))
    result.head.metadata("clusterStateSnapshot")
  }

  protected val derFixtures: Seq[String] = Seq(
    "single_speaker",
    "synthetic_2speaker",
    "synthetic_2speaker_gap0",
    "three_speakers",
    "four_speakers",
    "four_speakers_gap0",
    "boundary_turn",
    "long_multi_chunk")

  /** Measured on these fixtures: total 10-12.5%, confusion near 0. */
  protected val totalDerBudget = 0.15
  protected val confusionBudget = 0.01

  protected case class Der(total: Double, confusion: Double)

  protected def assertDerWithinBudget(name: String, score: Der): Unit = {
    println(f"DER $name%-24s total ${score.total}%.4f confusion ${score.confusion}%.4f")
    assert(score.total <= totalDerBudget, f"$name: total DER ${score.total}%.4f")
    assert(score.confusion <= confusionBudget, f"$name: confusion ${score.confusion}%.4f")
  }

  protected def reference(name: String): Seq[RTTMSegment] = {
    val src = scala.io.Source.fromFile(s"$td/$name.reference.rttm")
    try RTTMExporter.fromRTTM(src.mkString)
    finally src.close()
  }

  /** Frame-level (10 ms) diarization error rate with no collar: missed speech, false alarm and
    * speaker confusion over total reference speech, under the best one-to-one mapping of output
    * labels to reference speakers. `confusion` is the speaker-confusion part alone.
    */
  protected def der(ref: Seq[RTTMSegment], hyp: Seq[Annotation]): Der = {
    val refSpans = ref.map(s =>
      (s.speaker, math.round(s.tbegSeconds * 100).toInt, math.round(s.tendSeconds * 100).toInt))
    val hypSpans = hyp.map(a => (a.result, a.begin / 10, a.end / 10))
    val frames = (refSpans ++ hypSpans).map(_._3).max
    def perFrame(spans: Seq[(String, Int, Int)]): Array[Set[String]] = {
      val out = Array.fill(frames)(Set.empty[String])
      spans.foreach { case (s, b, e) => (b until e).foreach(i => out(i) += s) }
      out
    }
    val r = perFrame(refSpans)
    val h = perFrame(hypSpans)
    val refSpeakers = refSpans.map(_._1).distinct
    val hypSpeakers = hypSpans.map(_._1).distinct
    val overlap = (for (hs <- hypSpeakers; rs <- refSpeakers)
      yield (hs, rs) -> r.indices.count(i => h(i)(hs) && r(i)(rs))).toMap
    val padded =
      refSpeakers ++ Seq.fill(math.max(0, hypSpeakers.length - refSpeakers.length))("")
    val bestCorrect = padded.permutations
      .map(p => hypSpeakers.zip(p).map(m => overlap.getOrElse(m, 0)).sum)
      .max
    val refSpeech = r.map(_.size).sum.toDouble
    val errors = r.indices.map(i => math.max(r(i).size, h(i).size)).sum - bestCorrect
    val confusion = r.indices.map(i => math.min(r(i).size, h(i).size)).sum - bestCorrect
    Der(errors / refSpeech, confusion / refSpeech)
  }

  protected def transcripts(anns: Seq[Annotation]): String =
    anns.map(_.metadata.getOrElse("transcript", "")).mkString(" ")
}

/** Parameter checks that need no model files, so they run in CI. */
class SpeakerDiarizerParamsTest extends AnyFlatSpec {

  "SpeakerDiarizer" should "be registered in the downloader, so Python pretrained() can load it" taggedAs FastTest in {
    assert(PythonResourceDownloader.keyToReader.get("SpeakerDiarizer").contains(SpeakerDiarizer))
  }

  "SpeakerDiarizer params" should "reject out-of-range values as soon as they are set" taggedAs FastTest in {
    val d = new SpeakerDiarizer()
    val invalid: Seq[(String, () => Any)] = Seq(
      "windowDuration 0" -> (() => d.setWindowDuration(0f)),
      "stepDuration 0" -> (() => d.setStepDuration(0f)),
      "onsetThreshold 1.5" -> (() => d.setOnsetThreshold(1.5f)),
      "offsetThreshold -0.1" -> (() => d.setOffsetThreshold(-0.1f)),
      "minDurationOn -1" -> (() => d.setMinDurationOn(-1f)),
      "minDurationOff -1" -> (() => d.setMinDurationOff(-1f)),
      "minSegmentDuration -1" -> (() => d.setMinSegmentDuration(-1f)),
      "numSpeakers 0" -> (() => d.setNumSpeakers(0)),
      "minSpeakers 0" -> (() => d.setMinSpeakers(0)),
      "maxSpeakers 0" -> (() => d.setMaxSpeakers(0)),
      "clusteringThreshold 2.5" -> (() => d.setClusteringThreshold(2.5f)),
      "overlapThreshold 2" -> (() => d.setOverlapThreshold(2f)),
      "maxChunkDurationSeconds 0" -> (() => d.setMaxChunkDurationSeconds(0f)),
      "chunkOverlapSeconds -1" -> (() => d.setChunkOverlapSeconds(-1f)),
      "maxEmbeddingClipSeconds -1" -> (() => d.setMaxEmbeddingClipSeconds(-1f)),
      "maxAsrClipSeconds -1" -> (() => d.setMaxAsrClipSeconds(-1f)))
    invalid.foreach { case (name, set) =>
      assertThrows[IllegalArgumentException](set())
      info(s"rejected $name")
    }
  }

  it should "reject settings that contradict each other before doing any work" taggedAs FastTest in {
    val row = Seq(Array(AnnotationAudio(AnnotatorType.AUDIO, Array.fill(16000)(0f), Map.empty)))
    val stepTooLong = new SpeakerDiarizer().setWindowDuration(2f).setStepDuration(3f)
    assert(
      intercept[IllegalArgumentException](stepTooLong.batchAnnotate(row)).getMessage
        .contains("stepDuration"))
    val minAboveMax = new SpeakerDiarizer().setMinSpeakers(5).setMaxSpeakers(3)
    assert(
      intercept[IllegalArgumentException](minAboveMax.batchAnnotate(row)).getMessage
        .contains("minSpeakers"))
  }
}
