package com.johnsnowlabs.nlp.annotators.coref
import com.johnsnowlabs.nlp.SparkAccessor.spark
import com.johnsnowlabs.nlp.annotator.SentenceDetectorDLModel
import com.johnsnowlabs.nlp.annotators.Tokenizer
import com.johnsnowlabs.nlp.annotators.common.TokenPieceTestUtils.piece
import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.tags.{Extraction, FastTest, SlowTest, TensorFlow, Text}
import org.apache.spark.ml.Pipeline
import org.apache.spark.sql.SparkSession
import org.scalatest.flatspec.AnyFlatSpec

class SpanBertCorefModelSpec extends AnyFlatSpec {
  implicit val session: SparkSession = spark

  import spark.implicits._

  "SpanBertCorefModel.joinMentionSpan" should "not drop a span that starts on a continuation piece" taggedAs FastTest in {
    // "Denver" tokenized as ["Den" (word-start), "##ver" (continuation)]; a mention span can start
    // mid-word on the continuation piece alone.
    val span = Array(piece("##ver", isWordStart = false))

    val joined = SpanBertCorefModel.joinMentionSpan(span)

    assert(joined == "ver")
  }

  "SpanBertCoref" should "should be serialized" taggedAs SlowTest in {
    SpanBertCorefModel
      .pretrained()
      .setMaxSegmentLength(384)
      .setCaseSensitive(true)
      .write
      .overwrite
      .save("./tmp_spanbertcoref")

    SpanBertCorefModel.load("./tmp_spanbertcoref")
  }

  "SpanBertCoref" should "process some text" taggedAs (SlowTest, TensorFlow, Extraction, Text) in {
    val data = Seq("John told Mary he would like to borrow a book from her.")
      .toDF("text")

    val document = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val sentence = SentenceDetectorDLModel
      .pretrained()
      .setInputCols(Array("document"))
      .setOutputCol("sentences")

    val tokenizer = new Tokenizer()
      .setInputCols(Array("sentences"))
      .setOutputCol("tokens")

    val corefs = SpanBertCorefModel
      .pretrained()
      .setInputCols(Array("sentences", "tokens"))
      .setOutputCol("corefs")

    val pipeline = new Pipeline().setStages(Array(document, sentence, tokenizer, corefs))

    val result = pipeline.fit(data).transform(data)

    result
      .selectExpr("explode(corefs) as coref")
      .selectExpr("coref.result as token", "coref.metadata")
      .show(8, truncate = false)
  }

  "SpanBertCoref" should "not leave stray spaces around punctuation or contractions in mention text" taggedAs (SlowTest, TensorFlow, Extraction, Text) in {
    // Regression test: mention/cluster text used to be built with a naive word-start-token join
    // that never undid the extra spaces it introduces around punctuation and contractions (e.g.
    // "Levi ' s Stadium" instead of "Levi's Stadium"). Now cleaned up via
    // XXXForClassification.cleanUpTokenizationSpaces, the same helper RoBertaClassification/
    // MPNetClassification use for the identical problem.
    val data = Seq("Sarah's dog loves her. It's the happiest dog on the block.")
      .toDF("text")

    val document = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val sentence = SentenceDetectorDLModel
      .pretrained()
      .setInputCols(Array("document"))
      .setOutputCol("sentences")

    val tokenizer = new Tokenizer()
      .setInputCols(Array("sentences"))
      .setOutputCol("tokens")

    val corefs = SpanBertCorefModel
      .pretrained()
      .setInputCols(Array("sentences", "tokens"))
      .setOutputCol("corefs")

    val pipeline = new Pipeline().setStages(Array(document, sentence, tokenizer, corefs))

    val result = pipeline.fit(data).transform(data)

    val texts = result
      .selectExpr("explode(corefs) as coref")
      .selectExpr("coref.result as token")
      .as[String]
      .collect()

    val strayPatterns = Seq(" ' ", " 's", " n't", " 'm", " 've", " 're", " .", " ,", " ?", " !")
    texts.foreach { text =>
      strayPatterns.foreach { pattern =>
        assert(
          !text.contains(pattern),
          s"mention text '$text' still contains a stray-spacing artifact '$pattern'")
      }
    }
  }
}
