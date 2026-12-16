package com.johnsnowlabs.nlp.annotators.audio

import com.johnsnowlabs.nlp.annotator.Tokenizer
import com.johnsnowlabs.nlp.base.LightPipeline
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{Annotation, AnnotationAudio, AnnotatorType, AudioAssembler}
import com.johnsnowlabs.tags.SlowTest
import org.apache.spark.ml.Pipeline
import org.apache.spark.sql.{Dataset, Row, SparkSession}
import org.scalatest.flatspec.AnyFlatSpec

import scala.util.Using

class WhisperForCTCTest extends AnyFlatSpec with WhisperForCTCBehaviors {
  import spark.implicits._

  lazy val audioAssembler: AudioAssembler = new AudioAssembler()
    .setInputCol("audio_content")
    .setOutputCol("audio_assembler")

  lazy val rawFloats: Array[Float] = Using({
    val pathToFileWithFloats = "src/test/resources/audio/txt/librispeech_asr_0.txt"
    scala.io.Source.fromFile(pathToFileWithFloats)
  }) { bufferedSource =>
    bufferedSource
      .getLines()
      .map(_.split(",").head.trim.toFloat)
      .toArray
  }.get

  lazy val processedAudioFloats: Dataset[Row] = Seq(rawFloats).toDF("audio_content")

  // Needs to be added manually
  lazy val modelTf: WhisperForCTC = WhisperForCTC
    .pretrained("asr_whisper_tiny", "xx")
    .setInputCols("audio_assembler")
    .setOutputCol("document")

  lazy val modelOnnx: WhisperForCTC = WhisperForCTC
    .pretrained()
    .setInputCols("audio_assembler")
    .setOutputCol("document")

  behavior of "WhisperForCTC"

  it should behave like correctTranscriber(modelTf, "tf")
  it should behave like compatibleWithLightPipeline(modelTf, "tf")
  it should behave like serializableModel(modelTf, "tf")

  it should behave like correctTranscriber(modelOnnx, "onnx")
  it should behave like compatibleWithLightPipeline(modelOnnx, "onnx")
  it should behave like serializableModel(modelOnnx, "onnx")

}

trait WhisperForCTCBehaviors { this: AnyFlatSpec =>
  lazy val spark: SparkSession = ResourceHelper.spark
  import spark.implicits._

  val audioAssembler: AudioAssembler
  val processedAudioFloats: Dataset[Row]
  val rawFloats: Array[Float]

  def correctTranscriber(model: => WhisperForCTC, engine: => String): Unit = {
    it should s"correctly transform speech to text from already processed audio files ($engine)" taggedAs SlowTest in {
      val pipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, model))

      processedAudioFloats.printSchema()

      val pipelineDF = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)

      val transcribedAudio = Annotation.collect(pipelineDF, "document").head.head.getResult

      val expected =
        " Mr. Quilter is the apostle of the middle classes and we are glad to welcome his gospel."

      assert(transcribedAudio == expected)
    }

    it should s"correctly transcribe batches ($engine)" taggedAs SlowTest in {
      val batchAudioAnnotations =
        Seq(
          Array(rawFloats, rawFloats).map(new AnnotationAudio(AnnotatorType.AUDIO, _, Map.empty)))

      val result: Seq[Annotation] = model.batchAnnotate(batchAudioAnnotations).head

      val expected =
        " Mr. Quilter is the apostle of the middle classes and we are glad to welcome his gospel."

      result.foreach(transcription => assert(transcription.getResult == expected))

    }

    it should s"correctly work with Tokenizer ($engine)" taggedAs SlowTest in {

      val token = new Tokenizer()
        .setInputCols("document")
        .setOutputCol("token")

      val pipeline: Pipeline =
        new Pipeline().setStages(Array(audioAssembler, model, token))

      processedAudioFloats.printSchema()

      val pipelineDF = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)

      val tokens = Annotation.collect(pipelineDF, "token").head.map(_.getResult)

      println(tokens.mkString("Array(\"", "\", \"", "\")"))

      val expectedTokens = Array(
        "Mr",
        ".",
        "Quilter",
        "is",
        "the",
        "apostle",
        "of",
        "the",
        "middle",
        "classes",
        "and",
        "we",
        "are",
        "glad",
        "to",
        "welcome",
        "his",
        "gospel",
        ".")

      tokens.zip(expectedTokens).map { case (token, expected) => assert(token == expected) }

    }

    it should s"correctly transcribe speech to text from a different language ($engine)" taggedAs SlowTest in {

      val modelChangedLang: WhisperForCTC =
        model.setLanguage("<|de|>").setTask("<|transcribe|>")

      val pipeline: Pipeline =
        new Pipeline().setStages(Array(audioAssembler, modelChangedLang))

      processedAudioFloats.printSchema()

      val pipelineDF = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)

      val transcribedAudio = Annotation.collect(pipelineDF, "document").head.head.getResult

      val expectedText =
        " Die Kilder ist die Posse der Mittelklasse und wir klären zu den ganzen Kildern."

      assert(transcribedAudio == expectedText)
    }

    it should s"correctly transcribe and translate speech to text from a different language ($engine)" taggedAs SlowTest in {

      val modelChangedLangTask: WhisperForCTC =
        model.setLanguage("<|de|>").setTask("<|translate|>")

      val pipeline: Pipeline =
        new Pipeline().setStages(Array(audioAssembler, modelChangedLangTask))

      processedAudioFloats.printSchema()

      val pipelineDF = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)

      val transcribedAudio = Annotation.collect(pipelineDF, "document").head.head.getResult

      val expectedText =
        " Mr. Kfilter is the apostle of the middle classes and we are glad to welcome his gospel."

      assert(transcribedAudio == expectedText)
    }

    it should s"not generate on empty audio ($engine)" taggedAs SlowTest in {
      val pipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, model))

      val data = ResourceHelper.spark.read
        .option("inferSchema", value = true)
        .json("src/test/resources/audio/json/audio_floats.json")
        .select($"float_array".cast("array<float>").alias("audio_content"))

      val pipelineDF = pipeline.fit(data).transform(data)

      val transcribedAudio = Annotation.collect(pipelineDF, "document")

      // Last parsed row of the data has null audio. So the results should be empty.
      val lastRowResult = transcribedAudio.last.head.result
      assert(lastRowResult.isEmpty)

    }

  }

  def compatibleWithLightPipeline(model: => WhisperForCTC, engine: => String): Unit = {

    it should s"transform speech to text with LightPipeline ($engine)" taggedAs SlowTest in {
      val token = new Tokenizer()
        .setInputCols("document")
        .setOutputCol("token")

      val pipeline: Pipeline =
        new Pipeline().setStages(Array(audioAssembler, model, token))

      val pipelineModel = pipeline.fit(processedAudioFloats)
      val lightPipeline = new LightPipeline(pipelineModel)
      val result = lightPipeline.fullAnnotate(rawFloats)

      println(result("token"))
      assert(result("audio_assembler").nonEmpty)
      assert(result("document").nonEmpty)
      assert(result("token").nonEmpty)
    }

    it should s"transform several speeches to text with LightPipeline ($engine)" taggedAs SlowTest in {
      val token = new Tokenizer()
        .setInputCols("document")
        .setOutputCol("token")

      val pipeline: Pipeline =
        new Pipeline().setStages(Array(audioAssembler, model, token))

      val processedAudioFloats = Seq(rawFloats).toDF("audio_content")

      val pipelineModel = pipeline.fit(processedAudioFloats)
      val lightPipeline = new LightPipeline(pipelineModel)
      val results = lightPipeline.fullAnnotate(Array(rawFloats, rawFloats))

      results.foreach { result =>
        println(result("token"))
        assert(result("audio_assembler").nonEmpty)
        assert(result("document").nonEmpty)
        assert(result("token").nonEmpty)
      }
    }
  }
  def serializableModel(model: => WhisperForCTC, engine: => String): Unit = {
    it should s"be serializable ($engine)" taggedAs SlowTest in {

      val pipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, model))

      val pipelineModel = pipeline.fit(processedAudioFloats)
      pipelineModel.stages.last
        .asInstanceOf[WhisperForCTC]
        .write
        .overwrite()
        .save("./tmp_whisper_model")

      val loadedModel = WhisperForCTC.load("./tmp_whisper_model")
      val newPipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, loadedModel))

      newPipeline
        .fit(processedAudioFloats)
        .transform(processedAudioFloats)
        .select("document")
        .show(10, truncate = false)
    }
  }
}

class WhisperForCTCRepetitionParamsSpec extends AnyFlatSpec with ScratchAudioTestFixtures {

  private lazy val whisperPkgPath = s"$scratch/models/whisper_pkg"
  private val spark = ResourceHelper.spark

  private def freshModel(): WhisperForCTC =
    WhisperForCTC
      .loadSavedModel(whisperPkgPath, spark)
      .setInputCols("audio_assembler")
      .setOutputCol("document")

  private def run(model: WhisperForCTC, samples: Array[Float]): Seq[Annotation] = {
    val row = Array(AnnotationAudio(AnnotatorType.AUDIO, samples, Map.empty))
    model.batchAnnotate(Seq(row)).head
  }

  private lazy val repeatedSpeech: Array[Float] = {
    val clip = audio("single_speaker")
    clip ++ clip
  }

  "WhisperForCTC.setRepetitionPenalty" should "change greedy output on speech that verbatim-repeats itself" taggedAs SlowTest in {
    val baseline = run(freshModel().setRepetitionPenalty(1.0), repeatedSpeech)
    val penalized = run(freshModel().setRepetitionPenalty(1.8), repeatedSpeech)

    println(s"[WhisperForCTC repetitionPenalty] baseline=${text(baseline)}")
    println(s"[WhisperForCTC repetitionPenalty] penalized=${text(penalized)}")
    assert(text(baseline).nonEmpty && text(penalized).nonEmpty)
    assert(
      text(baseline) != text(penalized),
      "the same fix verified through SpeakerDiarizer must also take effect through " +
        "WhisperForCTC's own batchAnnotate path, since both share Whisper.getLogitProcessors")
  }

  it should "leave output unchanged at the default penalty of 1.0" taggedAs SlowTest in {
    val a = run(freshModel(), repeatedSpeech)
    val b = run(freshModel().setRepetitionPenalty(1.0), repeatedSpeech)
    assert(text(a) == text(b))
  }

  "repetitionPenalty/noRepeatNgramSize" should "survive a WhisperForCTC save/load round trip" taggedAs SlowTest in {
    val original = freshModel().setRepetitionPenalty(1.8).setNoRepeatNgramSize(3)
    val path = s"$scratch/models/save_test_whisperctc_repetition_params"
    original.write.overwrite().save(path)
    val reloaded = WhisperForCTC.load(path)

    assert(reloaded.getRepetitionPenalty == 1.8)
    assert(reloaded.getNoRepeatNgramSize == 3)

    val reloadedResult =
      run(reloaded.setInputCols("audio_assembler").setOutputCol("document"), repeatedSpeech)
    val baseline = run(freshModel().setRepetitionPenalty(1.0), repeatedSpeech)
    println(s"[WhisperForCTC save/load] reloaded=${text(reloadedResult)}")
    assert(
      text(reloadedResult) != text(baseline),
      "the reloaded model must actually apply the restored repetitionPenalty during inference, " +
        "not just report the right value from a getter")
  }
}

class WhisperForCTCOutputTimestampsSpec extends AnyFlatSpec with ScratchAudioTestFixtures {

  private lazy val whisperPkgPath = s"$scratch/models/whisper_pkg"
  private val spark = ResourceHelper.spark

  private def freshModel(): WhisperForCTC =
    WhisperForCTC
      .loadSavedModel(whisperPkgPath, spark)
      .setInputCols("audio_assembler")
      .setOutputCol("document")

  private def run(model: WhisperForCTC, samples: Array[Float]): Seq[Annotation] = {
    val row = Array(AnnotationAudio(AnnotatorType.AUDIO, samples, Map.empty))
    model.batchAnnotate(Seq(row)).head
  }

  private def times(a: Annotation): (Int, Int) =
    (a.metadata("beginMs").toInt, a.metadata("endMs").toInt)

  "WhisperForCTC.setOutputTimestamps" should "put each segment's times in its metadata" taggedAs SlowTest in {
    val result = run(freshModel().setOutputTimestamps(true), audio("long_turn_45s"))

    assert(result.nonEmpty, "expected at least one transcribed segment")
    println(s"[outputTimestamps] segments=${result.map(a => (times(a), a.result))}")
    assert(
      result.map(times).exists { case (from, to) => to > from },
      s"expected at least one segment with a real, non-zero duration, got ${result.map(times)}")
    assert(
      result.map(times).forall { case (from, to) => from >= 0 && to >= from },
      s"the times must be valid non-negative milliseconds, got ${result.map(times)}")
    assert(
      text(result).nonEmpty,
      "timestamped segments must still carry real transcribed text, not just timing")
  }

  it should "transcribe the same words as without timestamps, in segments that move forward" taggedAs SlowTest in {
    def words(anns: Seq[Annotation]): Seq[String] =
      text(anns).toLowerCase.split("[^a-z']+").filter(_.nonEmpty).toSeq
    Seq("single_speaker", "three_speakers").foreach { name =>
      val clip = audio(name).take(28 * 16000)
      val segments = run(freshModel().setOutputTimestamps(true), clip)
      val plain = words(run(freshModel(), clip))
      val timed = words(segments)
      val spans = segments.map(times)
      assert(spans.forall { case (from, to) => to > from }, spans)
      assert(spans.zip(spans.drop(1)).forall { case (a, b) => a._2 <= b._1 }, spans)
      assert(math.abs(timed.length - plain.length) <= plain.length * 0.1, s"$timed vs $plain")
      assert(timed.intersect(plain).length >= plain.length * 0.8, s"$timed vs $plain")
    }
  }

  it should "keep every word of every segment for the annotators after it" taggedAs SlowTest in {
    import spark.implicits._
    val df = Seq(audio("three_speakers").take(28 * 16000)).toDF("audio_content")
    val assembler =
      new AudioAssembler().setInputCol("audio_content").setOutputCol("audio_assembler")
    val tokenizer = new Tokenizer().setInputCols("document").setOutputCol("token")
    val result = new Pipeline()
      .setStages(Array(assembler, freshModel().setOutputTimestamps(true), tokenizer))
      .fit(df)
      .transform(df)
    val segments = Annotation.collect(result, "document").head.toSeq
    val tokens = Annotation.collect(result, "token").head.toSeq
    assert(segments.length > 1)

    val transcript = segments.map(_.result).mkString
    (segments ++ tokens).foreach(a =>
      assert(transcript.substring(a.begin, a.end + 1) == a.result, a))
    assert(tokens.map(_.result).mkString == transcript.replaceAll("\\s", ""))
  }

  it should "leave the times out when disabled (the default)" taggedAs SlowTest in {
    val result = run(freshModel(), audio("single_speaker"))
    assert(result.nonEmpty)
    assert(result.forall(a => a.begin == 0 && !a.metadata.contains("beginMs")))
  }

  "a short clip next to a long one in the same row" should "end where it ends on its own" taggedAs SlowTest in {
    val clips =
      Seq(audio("single_speaker").take(4 * 16000), audio("three_speakers").take(28 * 16000))
    val settings: Seq[WhisperForCTC => WhisperForCTC] = Seq(
      identity,
      _.setNoRepeatNgramSize(3),
      _.setRepetitionPenalty(1.2),
      _.setOutputTimestamps(true).setNoRepeatNgramSize(3))
    settings.foreach { set =>
      val model = set(freshModel())
      val alone = clips.map(run(model, _).map(_.result).mkString)
      val row = clips.map(AnnotationAudio(AnnotatorType.AUDIO, _, Map.empty)).toArray
      val together = model.batchAnnotate(Seq(row)).head.map(_.result).mkString
      assert(together == alone.mkString)
    }
  }
}
