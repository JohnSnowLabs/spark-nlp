package com.johnsnowlabs.nlp.annotators.audio

import com.johnsnowlabs.ml.ai.Whisper
import com.johnsnowlabs.ml.ai.util.Diarization.{AudioResampler, RTTMExporter, RTTMSegment}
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

  "minDurationOff" should "join one speaker's turns across short pauses, without changing who speaks" taggedAs SlowTest in {
    // single_speaker is three sentences with pauses of about 1s and 1.3s between them.
    val apart = run(freshDiarizer().setMinDurationOff(0f), audio("single_speaker"))
    val joined = run(freshDiarizer().setMinDurationOff(2f), audio("single_speaker"))
    assert(apart.length == 3, labelled(apart))
    assert(joined.length == 1, labelled(joined))
    assert(joined.head.begin == apart.head.begin && joined.head.end == apart.last.end)

    val two = run(freshDiarizer().setMinDurationOff(30f), audio("synthetic_2speaker"))
    assert(speakers(two).distinct.length == 2, labelled(two))
    assert(
      speakers(two).sliding(2).forall(p => p.head != p.last),
      "different speakers stay apart")
    assertDerWithinBudget("joined", der(reference("synthetic_2speaker"), two))
  }

  it should "never build a turn longer than maxAsrClipSeconds" taggedAs SlowTest in {
    val result = run(
      freshDiarizer().setMinDurationOff(2f).setMaxAsrClipSeconds(12f),
      audio("single_speaker"))
    assert(result.length == 2, labelled(result))
    assert(result.forall(a => a.end - a.begin <= 12000), labelled(result))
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

  "channelMode=stereo" should "give each channel's speech its own turns, even with the other party leaking in" taggedAs SlowTest in {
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
    // With and without the other party 30dB down on each channel, as on a real line.
    Seq(0f, 0.03f).foreach { leak =>
      def leaky(speaker: String, other: String): Array[Float] =
        channel(speaker).zip(channel(other)).map { case (own, far) => own + leak * far }
      val row = Array(
        AnnotationAudio(AnnotatorType.AUDIO, leaky("GT_A", "GT_B"), Map.empty),
        AnnotationAudio(AnnotatorType.AUDIO, leaky("GT_B", "GT_A"), Map.empty))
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

    // Broken samples on one channel must not stop the leak being gated out of the other.
    def line(speaker: String, other: String): Array[Float] =
      channel(speaker).zip(channel(other)).map { case (own, far) => own + 0.03f * far }
    val broken = line("GT_B", "GT_A")
    (0 until broken.length by 3000).foreach(broken(_) = Float.NaN)
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, line("GT_A", "GT_B"), Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, broken, Map.empty))
    val left = freshDiarizer()
      .setChannelMode("stereo")
      .batchAnnotate(Seq(row))
      .head
      .filter(_.result == "SPEAKER_00")
    assert(der(ref.filter(_.speaker == "GT_A"), left).total <= totalDerBudget, labelled(left))
  }

  it should "flag a turn as overlap when the other channel talks at the same time" taggedAs SlowTest in {
    val speech = audio("single_speaker")
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, speech, Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, speech.reverse, Map.empty))
    val result = freshDiarizer().setChannelMode("stereo").batchAnnotate(Seq(row)).head
    assert(result.exists(_.metadata("overlap") == "true"), labelled(result))
  }

  it should "not need the voiceprint model unless voiceprints are asked for" taggedAs SlowTest in {
    val segmentation = freshDiarizer().getModelIfNotSet.segmentationWrapper
    def diarizer(embedding: com.johnsnowlabs.ml.onnx.OnnxWrapper) = new SpeakerDiarizer()
      .setInputCols("left", "right")
      .setOutputCol("speakers")
      .setChannelMode("stereo")
      .setModelIfNotSet(spark, segmentation, embedding)
    val speech = audio("single_speaker")
    val row = Array(speech, new Array[Float](speech.length))
      .map(AnnotationAudio(AnnotatorType.AUDIO, _, Map.empty))
    // The segmentation model in its place fails on every turn.
    val broken = diarizer(segmentation).batchAnnotate(Seq(row)).head
    assert(speakers(broken).distinct == Seq("SPEAKER_00"), labelled(broken))

    val working = diarizer(freshDiarizer().getModelIfNotSet.embeddingWrapper)
      .setPersistEmbeddings(true)
      .batchAnnotate(Seq(row))
      .head
    assert(labelled(working) == labelled(broken))
    assert(working.forall(_.embeddings.length > 1))
  }

  it should "not silence a quiet speaker because the other channel is loud without speech" taggedAs SlowTest in {
    // Hold music or line noise, more than 15dB over the voice. It used to erase the voice.
    val quiet = audio("single_speaker").map(_ * 0.05f)
    val random = new scala.util.Random(7)
    val noise = Array.fill(quiet.length)((random.nextGaussian() * 0.1).toFloat)
    val row = Array(
      AnnotationAudio(AnnotatorType.AUDIO, quiet, Map.empty),
      AnnotationAudio(AnnotatorType.AUDIO, noise, Map.empty))
    def voice(threshold: Float): Seq[(String, Int, Int)] = {
      val d = freshDiarizer().setChannelMode("stereo").setCrosstalkThreshold(threshold)
      labelled(d.batchAnnotate(Seq(row)).head.filter(_.metadata("channel") == "0"))
    }
    assert(voice(0f).nonEmpty)
    assert(voice(15f) == voice(0f))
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
      .setMinDurationOff(0f) // count raw turns: joining pauses would hide a split
      .setMaxChunkDurationSeconds(4.0f)
      .setChunkOverlapSeconds(2.0f)
    val withoutContext = freshDiarizer()
      .setMinDurationOn(0.3f)
      .setMinDurationOff(0f) // count raw turns: joining pauses would hide a split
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

  it should "keep two speakers apart when a chunk ends right where one takes over from the other" taggedAs SlowTest in {
    val name = "synthetic_2speaker_gap0"
    val change = reference(name).map(_.tbegSeconds).sorted.apply(1)
    val uncut = run(freshDiarizer(), audio(name)).map(_.result)
    Seq(-0.1, 0.0, 0.1).foreach { shift =>
      val d = freshDiarizer().setMaxChunkDurationSeconds((change + shift).toFloat)
      val result = run(d, audio(name))
      assert(result.map(_.result) == uncut, labelled(result))
      assertDerWithinBudget(name, der(reference(name), result))
    }
  }

  "a segmentation model that always fails" should "be reported instead of looking like silence" taggedAs SlowTest in {
    val embedding = freshDiarizer().getModelIfNotSet.embeddingWrapper
    val broken = new SpeakerDiarizer()
      .setInputCols("audio_assembler")
      .setOutputCol("speakers")
      .setModelIfNotSet(spark, segmentation = embedding, embedding = embedding)
    val samples = audio("single_speaker")
    val result = run(broken, samples)
    assert(labelled(result) == Seq(("UNKNOWN", 0, math.round(samples.length / 16.0f))))
    assert(result.head.metadata("error") == "segmentation_failed")
    assert(result.head.metadata.contains("segmentationWarning"))
  }

  "priorStateCol" should "keep a voice on its earlier label, even when a new voice speaks first" taggedAs SlowTest in {
    // three_speakers: voice A from 0s, voice B from 7s. The earlier call only heard B, so B must
    // keep that call's label and A must get a new one. Without the state, A would be SPEAKER_00.
    val result =
      runRows(freshDiarizer(), Seq(audio("three_speakers") -> stateFromVoiceB())).head
    assert(labelAt(result, 11.0).contains(voiceBLabel), labelled(result))
    assert(labelAt(result, 3.0).exists(_ != voiceBLabel), labelled(result))
    assert(
      result.forall(a => !a.metadata.keys.exists(_.contains("PriorState"))),
      "the state is an input, it must not show up in the output metadata")
  }

  it should "keep the label of someone talking alone in a continued meeting" taggedAs SlowTest in {
    // The meeting profile expects at least 2 speakers, which used to rename the one talking.
    val voiceB = audio("three_speakers").slice(7 * 16000, 16 * 16000)
    val result =
      runRows(freshDiarizer().useProfile("meeting"), Seq(voiceB -> stateFromVoiceB())).head
    assert(speakers(result).distinct == Seq(voiceBLabel), labelled(result))
  }

  it should "give each row its own state, in any batch of a partition" taggedAs SlowTest in {
    val samples = audio("three_speakers")
    val state = stateFromVoiceB()
    val fresh = labelled(run(freshDiarizer(), samples))
    val Seq(first, second, third, fourth) = runRows(
      freshDiarizer().setBatchSize(1),
      Seq(samples -> state, samples -> "", samples -> (null: String), samples -> state))
    assert(labelled(second) == fresh, "an empty state starts from scratch")
    assert(labelled(third) == fresh, "a null state starts from scratch")
    assert(labelled(first) != fresh && labelled(fourth) == labelled(first))
  }

  it should "reject a column that is missing or not a string" taggedAs SlowTest in {
    import spark.implicits._
    val df = assembler.transform(Seq(audio("very_short")).toDF("audio_content"))
    Seq("no_such_column", "audio_content").foreach { column =>
      val ex = intercept[IllegalArgumentException] {
        freshDiarizer().setPriorStateCol(column).transform(df)
      }
      assert(ex.getMessage.contains("priorStateCol"), ex.getMessage)
    }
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

    val d2 = freshDiarizer().setMinDurationOn(0.3f).setNumSpeakers(2)
    val result = runRows(d2, Seq(audio("single_speaker") -> blob)).head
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

  "useProfile" should "set only the speaker bounds" taggedAs SlowTest in {
    Seq("call_center" -> ((1, 2)), "meeting" -> ((2, 12)), "podcast" -> ((1, 6))).foreach {
      case (profile, (min, max)) =>
        val d = freshDiarizer().useProfile(profile)
        assert((d.getMinSpeakers, d.getMaxSpeakers) == ((min, max)), profile)
        assert(d.getChannelMode == "mono" && !d.getTranscribe, profile)
    }
  }

  it should "never override a value set by hand, whichever comes first" taggedAs SlowTest in {
    val before = freshDiarizer().setMaxSpeakers(4).useProfile("meeting")
    val after = freshDiarizer().useProfile("meeting").setMaxSpeakers(4)
    Seq(before, after).foreach { d =>
      assert((d.getMinSpeakers, d.getMaxSpeakers) == ((2, 4)))
    }
  }

  it should "survive save/load" taggedAs SlowTest in {
    val path = java.nio.file.Files.createTempDirectory("diarizer profile").resolve("m").toString
    freshDiarizer().useProfile("meeting").write.overwrite().save(path)
    val loaded = SpeakerDiarizer.load(path)
    assert((loaded.getMinSpeakers, loaded.getMaxSpeakers) == ((2, 12)))
  }

  it should "reject an unknown profile name" taggedAs SlowTest in {
    assertThrows[IllegalArgumentException] {
      freshDiarizer().useProfile("bogus_profile")
    }
  }

  "setSamplingRate" should "give the same speakers for audio recorded at another rate" taggedAs SlowTest in {
    val samples = audio("synthetic_2speaker")
    // 8 kHz audio has nothing above 4 kHz, which costs a little accuracy at the turn edges
    // (16% total against 12% at 16 kHz) but none in telling the speakers apart.
    Seq(8000 -> 0.20, 44100 -> totalDerBudget).foreach { case (rate, budget) =>
      val result =
        run(freshDiarizer().setSamplingRate(rate), AudioResampler.resample(samples, 16000, rate))
      assert(speakers(result).distinct.length == 2, s"$rate Hz: ${labelled(result)}")
      val score = der(reference("synthetic_2speaker"), result)
      println(f"DER $rate Hz total ${score.total}%.4f confusion ${score.confusion}%.4f")
      assert(score.total <= budget, f"$rate Hz: total DER ${score.total}%.4f")
      assert(score.confusion <= confusionBudget, f"$rate Hz: confusion ${score.confusion}%.4f")
    }
  }

  "audio samples" should "be rejected when they look like unscaled 16-bit integers" taggedAs SlowTest in {
    val unscaled = audio("synthetic_2speaker").map(_ * 32768f)
    val ex = intercept[IllegalArgumentException](run(freshDiarizer(), unscaled))
    assert(ex.getMessage.contains("32768"), ex.getMessage)
  }

  "transcribe" should "fail clearly on a model without Whisper instead of returning no text" taggedAs SlowTest in {
    import spark.implicits._
    val d = freshDiarizer().setTranscribe(true)
    val fromRows = intercept[IllegalArgumentException](run(d, audio("very_short")))
    assert(fromRows.getMessage.contains("Whisper"), fromRows.getMessage)
    // on the driver, before any Spark job starts
    val df = assembler.transform(Seq(audio("very_short")).toDF("audio_content"))
    val fromTransform = intercept[IllegalArgumentException](d.transform(df))
    assert(fromTransform.getMessage.contains("Whisper"), fromTransform.getMessage)
  }

  it should "leave metadata(\"transcript\") absent by default" taggedAs SlowTest in {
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

  it should "transcribe a turn longer than maxAsrClipSeconds to its end" taggedAs SlowTest in {
    // The fixture without its pauses, so turns get long.
    val speech = run(freshDiarizer(), audio("long_turn_45s")).toArray
      .flatMap(a => audio("long_turn_45s").slice(a.begin * 16, a.end * 16))
      .take(28 * 16000)
    def transcribed(maxSeconds: Float) =
      run(freshDiarizerWithAsr().setTranscribe(true).setMaxAsrClipSeconds(maxSeconds), speech)
    def words(anns: Seq[Annotation]) =
      transcripts(anns).toLowerCase.split("[^a-z']+").filter(_.length > 3).toSeq
    val pieces = transcribed(5f)
    assert(pieces.exists(a => a.end - a.begin > 9000), labelled(pieces))
    val expected = words(transcribed(30f))
    val found = words(pieces)
    println(s"[long turn] ${found.length} words in pieces, ${expected.length} whole")
    assert(found.intersect(expected).length >= expected.length * 0.8, s"$found vs $expected")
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

  it should "be ignored by an English-only model instead of corrupting its prompt" taggedAs SlowTest in {
    // The same Whisper, configured like an English-only one: it forces just one token.
    val models = freshDiarizerWithAsr().getModelIfNotSet
    val whisper = models.whisper.get
    val englishOnly = new Whisper(
      None,
      whisper.onnxWrappers,
      None,
      preprocessor = whisper.preprocessor,
      vocabulary = whisper.vocabulary,
      addedSpecialTokens = whisper.addedSpecialTokens,
      generationConfig =
        whisper.generationConfig.copy(forcedDecoderIds = Some(Array((1, 50363)))))
    assert(whisper.isMultilingual && !englishOnly.isMultilingual)
    val d = new SpeakerDiarizer()
      .setInputCols("audio_assembler")
      .setOutputCol("speakers")
      .setTranscribe(true)
      .setModelIfNotSet(
        spark,
        models.segmentationWrapper,
        models.embeddingWrapper,
        Some(englishOnly))
    val plain = transcripts(run(d, audio("single_speaker")))
    assert(plain.trim.nonEmpty)
    d.setAsrLanguage("<|fr|>").setAsrTask("<|translate|>")
    assert(transcripts(run(d, audio("single_speaker"))) == plain)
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

  it should "add the second speaker only when includeOverlappedSpeakers is on" taggedAs SlowTest in {
    def diarizer = freshDiarizer().setMinDurationOn(0.3f).setMinDurationOff(0.3f)
    val plain = run(diarizer, audio("overlapping_speech"))
    val both = run(diarizer.setIncludeOverlappedSpeakers(true), audio("overlapping_speech"))
    val (added, rest) = both.partition(_.metadata.get("secondarySpeaker").contains("true"))
    assert(
      rest.map(a => (a.begin, a.end, a.result)) == plain.map(a => (a.begin, a.end, a.result)))
    assert(added.nonEmpty, labelled(both))
    added.foreach { x =>
      assert(
        rest.exists(a => a.result != x.result && a.begin < x.end && x.begin < a.end),
        s"an added turn must sit on top of someone else's: ${labelled(both)}")
    }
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

  /** Runs one row per (samples, prior state) pair through a pipeline, in a single partition. */
  protected def runRows(
      diarizer: SpeakerDiarizer,
      rows: Seq[(Array[Float], String)]): Seq[Seq[Annotation]] = {
    import spark.implicits._
    val df = rows.toDF("audio_content", "state").coalesce(1)
    val stages = Array(assembler, diarizer.setPriorStateCol("state"))
    Annotation
      .collect(new Pipeline().setStages(stages).fit(df).transform(df), "speakers")
      .map(_.toSeq)
      .toSeq
  }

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
      "maxAsrClipSeconds -1" -> (() => d.setMaxAsrClipSeconds(-1f)),
      "asrLanguage four letters" -> (() => d.setAsrLanguage("<|abcd|>")),
      "asrLanguage no brackets" -> (() => d.setAsrLanguage("english")),
      // Python sets the param directly, without going through the setter.
      "channelMode quad" -> (() => d.channelMode.w("quad")))
    invalid.foreach { case (name, set) =>
      assertThrows[IllegalArgumentException](set())
      info(s"rejected $name")
    }
  }

  it should "accept Whisper's three-letter languages" taggedAs FastTest in {
    Seq("<|en|>", "<|haw|>", "<|yue|>").foreach { language =>
      assert(new SpeakerDiarizer().setAsrLanguage(language).getAsrLanguage.contains(language))
    }
  }

  "loadSavedModel" should "reject a Whisper export that is not ONNX before loading anything" taggedAs FastTest in {
    val folder = java.nio.file.Files.createTempDirectory("tf_whisper")
    try {
      java.nio.file.Files.createDirectory(folder.resolve("assets"))
      java.nio.file.Files.createFile(folder.resolve("saved_model.pb"))
      val error = intercept[IllegalArgumentException](
        SpeakerDiarizer.loadSavedModel("not_read", ResourceHelper.spark, folder.toString))
      assert(error.getMessage.contains("ONNX"))
    } finally org.apache.commons.io.FileUtils.deleteDirectory(folder.toFile)
  }

  "SpeakerDiarizer params" should "reject settings that contradict each other before doing any work" taggedAs FastTest in {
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
