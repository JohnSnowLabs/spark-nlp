/*
 * Copyright 2017-2026 John Snow Labs
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.johnsnowlabs.nlp.annotators.classifier.dl

import com.johnsnowlabs.nlp.annotators.Tokenizer
import com.johnsnowlabs.nlp.annotators.common.{IndexedToken, TokenizedSentence}
import com.johnsnowlabs.nlp.annotators.tokenizer.bpe.{ModernBertTokenizer, SpecialTokens}
import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.nlp.{Annotation, AnnotatorType}
import com.johnsnowlabs.tags.{FastTest, SlowTest}
import com.johnsnowlabs.util.Benchmark
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types.MetadataBuilder
import org.apache.spark.sql.{DataFrame, Row}
import org.json4s._
import org.json4s.jackson.JsonMethods._
import org.scalatest.flatspec.AnyFlatSpec

import java.nio.file.Files
import scala.io.Source

/** These tests need a ModernBERT token classifier that was exported for `loadSavedModel`
  * (`model.onnx` and `assets/tokenizer.json`, `assets/labels.txt`). Its folder is read from the
  * environment variable `MODERNBERT_TOKEN_CLASSIFIER_PATH`.
  *
  * The comparison against the HuggingFace implementation additionally needs a reference file,
  * read from `MODERNBERT_TOKEN_CLASSIFIER_GOLDEN`: JSON lines with the fields `id`, `text`,
  * `words` (`w`, `s16`, `e16`: the word and its begin and exclusive end in UTF-16 units, `tag`:
  * the label of the reference) and `windows` (`input_ids` of the reference tokenizer, including
  * the special tokens). Only records with exactly one window are compared, as the annotator does
  * not split long inputs.
  *
  * `MODERNBERT_TOKEN_CLASSIFIER_ADDED_TOKENS` is a second reference file for words that contain
  * added tokens of the tokenizer: JSON lines with the fields `word` and `input_ids` (the ids of
  * the reference tokenizer for that single word, including the special tokens).
  *
  * `MODERNBERT_TOKEN_CLASSIFIER_PAD_CASES` is a third reference file, with the fields of the
  * first one plus `score` for every word (the probability of its label): sentences that contain
  * the padding token `[PAD]` as a regular word.
  *
  * Tests are canceled if the variables are not set. The tests tagged `FastTest` need neither a
  * model nor a reference file.
  */
class ModernBertForTokenClassificationTestSpec extends AnyFlatSpec {

  import ResourceHelper.spark.implicits._

  private val modelPath: Option[String] = sys.env.get("MODERNBERT_TOKEN_CLASSIFIER_PATH")
  private val goldenPath: Option[String] = sys.env.get("MODERNBERT_TOKEN_CLASSIFIER_GOLDEN")

  private val addedTokensPath: Option[String] =
    sys.env.get("MODERNBERT_TOKEN_CLASSIFIER_ADDED_TOKENS")

  private val padCasesPath: Option[String] =
    sys.env.get("MODERNBERT_TOKEN_CLASSIFIER_PAD_CASES")

  private case class GoldenWord(
      w: String,
      s16: Int,
      e16: Int,
      tag: String,
      score: Option[Double] = None)
  private case class GoldenNote(
      id: String,
      text: String,
      words: Seq[GoldenWord],
      inputIds: Seq[Seq[Int]])

  private lazy val tokenClassifier: ModernBertForTokenClassification = {
    assume(modelPath.isDefined, "MODERNBERT_TOKEN_CLASSIFIER_PATH is not set")
    ModernBertForTokenClassification
      .loadSavedModel(modelPath.get, ResourceHelper.spark)
      .setInputCols(Array("token", "document"))
      .setOutputCol("label")
      .setCaseSensitive(true)
      .setMaxSentenceLength(512)
  }

  /** All records of the reference file that fit into a single window and have words */
  private lazy val goldenNotes: Seq[GoldenNote] = {
    assume(goldenPath.isDefined, "MODERNBERT_TOKEN_CLASSIFIER_GOLDEN is not set")
    readNotes(goldenPath.get)
  }

  private def readNotes(path: String): Seq[GoldenNote] = {
    implicit val formats: DefaultFormats.type = DefaultFormats
    val source = Source.fromFile(path, "UTF-8")
    try {
      source
        .getLines()
        .filter(_.trim.nonEmpty)
        .map { line =>
          val json = parse(line)
          GoldenNote(
            (json \ "id").extract[String],
            (json \ "text").extract[String],
            (json \ "words").extract[List[JValue]].map { word =>
              GoldenWord(
                (word \ "w").extract[String],
                (word \ "s16").extract[Int],
                (word \ "e16").extract[Int],
                (word \ "tag").extract[String],
                (word \ "score").extractOpt[Double])
            },
            (json \ "windows")
              .extract[List[JValue]]
              .map(window => (window \ "input_ids").extract[List[Int]]))
        }
        .filter(note => note.inputIds.length == 1 && note.words.nonEmpty)
        .toList
    } finally source.close()
  }

  /** Creates a DataFrame with a `document` column and a `token` column that holds exactly the
    * given words, so that no tokenizer of Spark NLP is involved.
    */
  private def toDataFrame(notes: Seq[GoldenNote]): DataFrame = {
    val rows = notes.map { note =>
      val tokens = note.words.map(word =>
        Annotation(AnnotatorType.TOKEN, word.s16, word.e16 - 1, word.w, Map("sentence" -> "0")))
      (note.id, note.text, tokens)
    }

    val document = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val tokenMetadata =
      new MetadataBuilder().putString("annotatorType", AnnotatorType.TOKEN).build
    document
      .transform(rows.toDF("id", "text", "token"))
      .withColumn("token", col("token").as("token", tokenMetadata))
  }

  private def collectLabels(dataFrame: DataFrame): Map[String, Seq[Annotation]] =
    dataFrame
      .select("id", "label")
      .collect()
      .map(row => (row.getString(0), row.getSeq[Row](1).map(Annotation(_))))
      .toMap

  "ModernBertForTokenClassification" should "encode words like the reference tokenizer" taggedAs SlowTest in {

    val model = tokenClassifier.getModelIfNotSet

    var totalIds = 0
    val mismatches = goldenNotes.flatMap { note =>
      val sentence = TokenizedSentence(
        note.words.map(word => IndexedToken(word.w, word.s16, word.e16 - 1)).toArray,
        0)
      val wordPieces = model.tokenizeWithAlignment(Seq(sentence), 512, caseSensitive = true)
      val inputIds = model.encode(wordPieces.map(pieces => (pieces, 0)), 512).head.toSeq
      totalIds += inputIds.length
      if (inputIds == note.inputIds.head) None else Some(note.id)
    }

    println(
      s"input ids: ${goldenNotes.length} notes, $totalIds ids, " +
        s"${goldenNotes.length - mismatches.length} notes equal to the reference")
    assert(mismatches.isEmpty, s"input ids differ from the reference for: $mismatches")
  }

  "ModernBertForTokenClassification" should "encode words with added tokens like the reference tokenizer" taggedAs SlowTest in {

    assume(addedTokensPath.isDefined, "MODERNBERT_TOKEN_CLASSIFIER_ADDED_TOKENS is not set")
    implicit val formats: DefaultFormats.type = DefaultFormats
    val model = tokenClassifier.getModelIfNotSet

    val source = Source.fromFile(addedTokensPath.get, "UTF-8")
    val cases =
      try {
        source
          .getLines()
          .filter(_.trim.nonEmpty)
          .map { line =>
            val json = parse(line)
            ((json \ "word").extract[String], (json \ "input_ids").extract[List[Int]])
          }
          // a token that is a single space is dropped by the annotator, like in the other
          // token classification annotators, and can not be compared
          .filter { case (word, _) => word != " " }
          .toList
      } finally source.close()

    val mismatches = cases.flatMap { case (word, expectedIds) =>
      val sentence = TokenizedSentence(Array(IndexedToken(word, 0, word.length - 1)), 0)
      val wordPieces = model.tokenizeWithAlignment(Seq(sentence), 512, caseSensitive = true)
      val inputIds = model.encode(wordPieces.map(pieces => (pieces, 0)), 512).head.toSeq
      if (inputIds == expectedIds) None else Some(word)
    }

    println(
      s"added tokens: ${cases.length} words, " +
        s"${cases.length - mismatches.length} words equal to the reference")
    assert(cases.nonEmpty)
    assert(mismatches.isEmpty, s"input ids differ from the reference for: $mismatches")
  }

  "ModernBertForTokenClassification" should "predict the tags of the reference" taggedAs SlowTest in {

    val labels = collectLabels(tokenClassifier.transform(toDataFrame(goldenNotes)))

    var totalTokens = 0
    var equalTokens = 0
    val mismatches = goldenNotes.flatMap { note =>
      val predicted = labels(note.id).map(label => (label.begin, label.end, label.result))
      val expected = note.words.map(word => (word.s16, word.e16 - 1, word.tag))
      totalTokens += expected.length
      equalTokens += expected.zip(predicted).count { case (e, p) => e == p }
      if (predicted == expected) None else Some(note.id)
    }

    println(
      s"tags: ${goldenNotes.length} notes, $equalTokens of $totalTokens tokens equal to the reference")
    assert(mismatches.isEmpty, s"tags differ from the reference for: $mismatches")
  }

  "ModernBertForTokenClassification" should "treat a [PAD] token inside a sentence like the reference" taggedAs SlowTest in {

    assume(padCasesPath.isDefined, "MODERNBERT_TOKEN_CLASSIFIER_PAD_CASES is not set")
    val notes = readNotes(padCasesPath.get)
    val model = tokenClassifier.getModelIfNotSet

    val sentences = notes.map { note =>
      TokenizedSentence(
        note.words.map(word => IndexedToken(word.w, word.s16, word.e16 - 1)).toArray,
        0)
    }
    val wordPieces = model.tokenizeWithAlignment(sentences, 512, caseSensitive = true)
    val padTokens = wordPieces.map(_.tokens.count(_.wordpiece == "[PAD]")).sum
    assert(padTokens > 0)

    // each sentence on its own: the ids of the reference, without padding
    wordPieces.zip(notes).foreach { case (pieces, note) =>
      assert(model.encode(Seq((pieces, 0)), 512).head.toSeq == note.inputIds.head, note.id)
    }

    // all sentences in one padded batch: a real [PAD] token is attended to, the padding is not
    val batch = model.encode(wordPieces.map(pieces => (pieces, 0)), 512)
    val mask = model.attentionMask(batch)
    assert(batch.map(_.length).distinct.length == 1)
    mask.zip(notes).foreach { case (sentenceMask, note) =>
      val length = note.inputIds.head.length
      assert(
        sentenceMask.toSeq == Seq.fill(length)(1L) ++ Seq.fill(batch.head.length - length)(0L))
    }
    assert(mask.exists(_.contains(0L)))

    // The sentences have different lengths, so they are padded when they are run in batches
    val labels = collectLabels(tokenClassifier.transform(toDataFrame(notes)))

    var totalTokens = 0
    var maxScoreDifference = 0.0
    val mismatches = notes.flatMap { note =>
      val predicted = labels(note.id).map(label => (label.begin, label.end, label.result))
      val expected = note.words.map(word => (word.s16, word.e16 - 1, word.tag))
      totalTokens += expected.length
      if (predicted == expected) {
        labels(note.id).zip(note.words).foreach { case (label, word) =>
          val difference = math.abs(label.metadata(label.result).toDouble - word.score.get)
          maxScoreDifference = math.max(maxScoreDifference, difference)
        }
        None
      } else Some(note.id)
    }

    println(
      s"pad token: ${notes.length} sentences, $padTokens [PAD] tokens, $totalTokens tokens, " +
        s"${notes.length - mismatches.length} sentences with the tags of the reference, " +
        s"largest score difference $maxScoreDifference")
    assert(mismatches.isEmpty, s"tags differ from the reference for: $mismatches")
    assert(maxScoreDifference < 1e-3)
  }

  "ModernBertForTokenClassification" should "have the documented defaults and annotator types" taggedAs FastTest in {

    val classifier = new ModernBertForTokenClassification()
    assert(classifier.getMaxSentenceLength == 512)
    assert(classifier.getBatchSize == 8)
    assert(classifier.getCaseSensitive)
    assert(
      classifier.inputAnnotatorTypes.sameElements(
        Array(AnnotatorType.DOCUMENT, AnnotatorType.TOKEN)))
    assert(classifier.outputAnnotatorType == AnnotatorType.NAMED_ENTITY)

    assert(classifier.setBatchSize(4).getBatchSize == 4)
    assert(!classifier.setCaseSensitive(false).getCaseSensitive)
  }

  "ModernBertForTokenClassification" should "return the labels and special token ids it was given" taggedAs FastTest in {

    val classifier = new ModernBertForTokenClassification()
      .setLabels(Map("O" -> 0, "B-PER" -> 1, "I-PER" -> 2))
      .setVocabulary(Map("[CLS]" -> 50281, "[SEP]" -> 50282, "[PAD]" -> 50283, "Ġthe" -> 5))
    assert(classifier.getClasses.toSet == Set("O", "B-PER", "I-PER"))
    assert(classifier.sentenceStartTokenId == 50281)
    assert(classifier.sentenceEndTokenId == 50282)
    assert(classifier.padTokenId == 50283)
  }

  "ModernBertForTokenClassification" should "not load a folder that is not an exported model" taggedAs FastTest in {

    def load(folder: java.nio.file.Path): IllegalArgumentException =
      intercept[IllegalArgumentException](
        ModernBertForTokenClassification.loadSavedModel(folder.toString, ResourceHelper.spark))

    val empty = Files.createTempDirectory("modernbertfortoken_empty")
    assert(load(empty).getMessage.contains("assets not found"))

    // an assets folder, but no model file of a supported engine
    val withoutModel = Files.createTempDirectory("modernbertfortoken_without_model")
    Files.createDirectory(withoutModel.resolve("assets"))
    assert(load(withoutModel).getMessage.contains("not supported or not correctly imported"))

    // a model file, but no tokenizer.json in the assets folder
    val withoutTokenizer = Files.createTempDirectory("modernbertfortoken_without_tokenizer")
    Files.createDirectory(withoutTokenizer.resolve("assets"))
    Files.createFile(withoutTokenizer.resolve("model.onnx"))
    assert(load(withoutTokenizer).getMessage.contains("tokenizer.json"))
  }

  "ModernBertForTokenClassification" should "not accept a maxSentenceLength without room for a word piece" taggedAs FastTest in {

    val classifier = new ModernBertForTokenClassification()
    Seq(0, 1, 2).foreach { value =>
      val error = intercept[IllegalArgumentException](classifier.setMaxSentenceLength(value))
      assert(error.getMessage.contains("maxSentenceLength"))
    }
    assert(intercept[IllegalArgumentException](classifier.setMaxSentenceLength(8193)) != null)
    // values that are set without the setter, like the Python API does
    Seq(2, 8193).foreach { value =>
      intercept[IllegalArgumentException](classifier.set(classifier.maxSentenceLength, value))
    }
    assert(classifier.setMaxSentenceLength(3).getMaxSentenceLength == 3)
    assert(classifier.setMaxSentenceLength(8192).getMaxSentenceLength == 8192)
  }

  /** A byte-level BPE vocabulary over the letters a to z that was not trained but made up: every
    * pair of letters and several thousand pairs of longer symbols can be merged. As in a trained
    * vocabulary every symbol is the result of exactly one merge, and of an earlier one than the
    * merges that use it.
    */
  private lazy val madeUpVocabulary: (Map[(String, String), Int], Map[String, Int]) = {
    val random = new scala.util.Random(1466)
    val letters = ('a' to 'z').map(_.toString)
    val symbols = scala.collection.mutable.ArrayBuffer[String](letters: _*)
    val known = scala.collection.mutable.Set[String](letters: _*)
    val merges = scala.collection.mutable.ArrayBuffer[(String, String)]()
    def add(first: String, second: String): Unit =
      if (known.add(first + second)) {
        merges += ((first, second))
        symbols += first + second
      }
    random.shuffle(for (first <- letters; second <- letters) yield (first, second)).foreach {
      case (first, second) => add(first, second)
    }
    while (merges.length < 12000) {
      val first = symbols(random.nextInt(symbols.length))
      val second = symbols(random.nextInt(symbols.length))
      if (first.length + second.length <= 4) add(first, second)
    }
    val pieces = Seq("[CLS]", "[SEP]", "[UNK]", "[MASK]", "[PAD]", "\u0120") ++ symbols
    (merges.zipWithIndex.toMap, pieces.zipWithIndex.toMap)
  }

  private def randomLetters(length: Int, seed: Int): String = {
    val random = new scala.util.Random(seed)
    Array.fill(length)(('a' + random.nextInt(26)).toChar).mkString
  }

  "ModernBertForTokenClassification" should "encode one very long token in bounded time" taggedAs FastTest in {

    val (merges, vocabulary) = madeUpVocabulary
    val model = new com.johnsnowlabs.ml.ai.ModernBertClassification(
      None,
      None,
      vocabulary("[CLS]"),
      vocabulary("[SEP]"),
      vocabulary("[PAD]"),
      Map("O" -> 0),
      merges,
      vocabulary,
      Map.empty)

    // for example a base64 attachment inside a note, which the Tokenizer keeps as one token
    val longToken = randomLetters(50000, seed = 1)
    val sentence = TokenizedSentence(
      Array(
        IndexedToken("before", 0, 5),
        IndexedToken(longToken, 7, 50006),
        IndexedToken("after", 50008, 50012)),
      0)

    val start = System.nanoTime()
    val wordPieces = model.tokenizeWithAlignment(Seq(sentence), 512, caseSensitive = true).head
    val seconds = (System.nanoTime() - start) / 1e9
    println(f"long token: 50000 letters encoded in $seconds%.2f s")

    assert(wordPieces.tokens.length == 510)
    assert(wordPieces.tokens.head.begin == 0 && wordPieces.tokens.last.begin == 7)
    assert(seconds < 10, "seconds for a token of 50000 letters")
  }

  /** The tokenizer of the annotator and one that merges parts of any length with the merge loop
    * that all BPE tokenizers share.
    */
  private def tokenizers(
      merges: Map[(String, String), Int],
      vocabulary: Map[String, Int],
      addedTokens: Map[String, Int]): (ModernBertTokenizer, ModernBertTokenizer) = {
    val specialTokens = SpecialTokens(
      vocabulary,
      startTokenString = "[CLS]",
      endTokenString = "[SEP]",
      unkTokenString = "[UNK]",
      maskTokenString = "[MASK]",
      padTokenString = "[PAD]",
      additionalStrings = addedTokens.keys.toArray)
    val withSharedLoop = new ModernBertTokenizer(merges, vocabulary, specialTokens) {
      override protected val longPartLength: Int = Int.MaxValue
    }
    (new ModernBertTokenizer(merges, vocabulary, specialTokens), withSharedLoop)
  }

  /** Words that are longer than the limit above which the annotator merges with its own loop */
  private def longWords: Seq[String] = {
    val random = new scala.util.Random(7)
    val base64 = ('A' to 'Z') ++ ('a' to 'z') ++ ('0' to '9') ++ Seq('+', '/')
    Seq.tabulate(12)(index => randomLetters(257 + 230 * index, seed = index)) ++
      Seq.fill(6)(Array.fill(300 + random.nextInt(2500))(base64(random.nextInt(64))).mkString) ++
      Seq(
        "a" * 1000,
        "ab" * 700,
        "abc" * 400 + "x" + "cba" * 400,
        "-" * 900,
        "0123456789" * 90,
        "\u00e9t\u00e9" * 300,
        "\u6f22\u5b57" * 400,
        randomLetters(600, seed = 99) + "==" + randomLetters(700, seed = 98))
  }

  private def differentWords(
      words: Seq[String],
      tokenizer: ModernBertTokenizer,
      withSharedLoop: ModernBertTokenizer): Seq[String] =
    words.filter { word =>
      val token = IndexedToken(word, 3, word.length + 2)
      val pieces = tokenizer.encodeWord(token).toSeq
      pieces.isEmpty || pieces != withSharedLoop.encodeWord(token).toSeq
    }

  "ModernBertForTokenClassification" should "encode a long token like the shared merge loop" taggedAs FastTest in {

    val (merges, vocabulary) = madeUpVocabulary
    val (tokenizer, withSharedLoop) = tokenizers(merges, vocabulary, Map.empty)
    val different = differentWords(longWords, tokenizer, withSharedLoop)
    assert(different.isEmpty, "words with other pieces")
  }

  "ModernBertForTokenClassification" should "encode a long token like the shared merge loop with the vocabulary of a model" taggedAs SlowTest in {

    val (tokenizer, withSharedLoop) = tokenizers(
      tokenClassifier.merges.getOrDefault,
      tokenClassifier.vocabulary.getOrDefault,
      tokenClassifier.addedTokens.getOrDefault)
    val words = longWords
    val different = differentWords(words, tokenizer, withSharedLoop)
    println(
      s"long tokens: ${words.length} words, " +
        s"${words.length - different.length} words equal to the shared merge loop")
    assert(different.isEmpty, "words with other pieces")
  }

  "ModernBertForTokenClassification" should "tag a document with one very long token in bounded time" taggedAs SlowTest in {

    val longToken = randomLetters(50000, seed = 1)
    val words = Seq("Mary", "lives", "in", "Berlin", ".", longToken, "John")
    val text = words.mkString(" ")
    var begin = 0
    val goldenWords = words.map { word =>
      val goldenWord = GoldenWord(word, begin, begin + word.length, "")
      begin += word.length + 1
      goldenWord
    }
    val data = toDataFrame(Seq(GoldenNote("long-token", text, goldenWords, Seq.empty)))

    val start = System.nanoTime()
    val labels = collectLabels(tokenClassifier.transform(data))("long-token")
    val seconds = (System.nanoTime() - start) / 1e9
    println(f"long token: document with a token of 50000 letters tagged in $seconds%.2f s")

    // the long token fills the rest of the window, the word after it gets no label
    assert(labels.map(_.begin) == goldenWords.take(6).map(_.s16))
    assert(seconds < 60, "seconds for a document with a token of 50000 letters")
  }

  "ModernBertForTokenClassification" should "predict the same tags with another batch size" taggedAs SlowTest in {

    val notes = goldenNotes.take(16)
    val data = toDataFrame(notes)
    try {
      Seq(1, 3).foreach { batchSize =>
        val labels = collectLabels(tokenClassifier.setBatchSize(batchSize).transform(data))
        notes.foreach { note =>
          assert(
            labels(note.id).map(_.result) == note.words.map(_.tag),
            s"for ${note.id} with batch size $batchSize")
        }
      }
    } finally tokenClassifier.setBatchSize(8)
  }

  "ModernBertForTokenClassification" should "be saved and loaded correctly" taggedAs SlowTest in {

    val data = toDataFrame(goldenNotes.take(16))
    val expected = collectLabels(tokenClassifier.transform(data))

    Benchmark.time("Time to save ModernBertForTokenClassification model") {
      tokenClassifier.write.overwrite().save("./tmp_modernbertfortoken_model")
    }

    val loadedModel = ModernBertForTokenClassification.load("./tmp_modernbertfortoken_model")
    println(loadedModel.getClasses.mkString("Array(", ", ", ")"))
    assert(loadedModel.getClasses.toSet == tokenClassifier.getClasses.toSet)
    assert(loadedModel.getMaxSentenceLength == 512)

    val loaded = collectLabels(loadedModel.transform(data))
    assert(loaded.nonEmpty)
    assert(loaded == expected)
  }

  "ModernBertForTokenClassification" should "work in a pipeline that is saved and loaded" taggedAs SlowTest in {

    val ddd = Seq(
      "John Lenon was born in London and lived in Paris. My name is Sarah and I live in London",
      "Rare Hendrix song draft sells for almost $17,000.",
      "EU rejects German call to boycott British lamb .",
      "TORONTO 1996-08-21").toDF("text")

    val document = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val tokenizer = new Tokenizer()
      .setInputCols(Array("document"))
      .setOutputCol("token")

    val pipeline = new Pipeline().setStages(Array(document, tokenizer, tokenClassifier))

    val pipelineModel = pipeline.fit(ddd)
    val pipelineDF = pipelineModel.transform(ddd)

    pipelineDF.select("token.result").show(false)
    pipelineDF.select("label.result").show(false)

    val expected = pipelineDF.select("token.result", "label.result").collect().map { row =>
      assert(row.getSeq[String](0).length == row.getSeq[String](1).length)
      row.getSeq[String](1)
    }

    Benchmark.time("Time to save ModernBertForTokenClassification pipeline model") {
      pipelineModel.write.overwrite().save("./tmp_modernbertfortoken_pipeline")
    }

    val loadedPipelineModel = PipelineModel.load("./tmp_modernbertfortoken_pipeline")
    val loaded =
      loadedPipelineModel.transform(ddd).select("label.result").collect().map(_.getSeq[String](0))

    assert(loaded.toSeq == expected.toSeq)
  }

  "ModernBertForTokenClassification" should "return nothing for empty documents" taggedAs SlowTest in {

    val ddd = Seq("", " ", "\n\n\t ", "Dr. Mary Jones saw John Smith.").toDF("text")

    val document = new DocumentAssembler()
      .setInputCol("text")
      .setOutputCol("document")

    val tokenizer = new Tokenizer()
      .setInputCols(Array("document"))
      .setOutputCol("token")

    val pipeline = new Pipeline().setStages(Array(document, tokenizer, tokenClassifier))

    val labelCounts = pipeline
      .fit(ddd)
      .transform(ddd)
      .select("token.result", "label.result")
      .collect()
      .map(row => (row.getSeq[String](0).length, row.getSeq[String](1).length))

    assert(labelCounts.take(3).forall(_ == (0, 0)))
    assert(labelCounts.last._1 > 0 && labelCounts.last._1 == labelCounts.last._2)
  }

  "ModernBertForTokenClassification" should "truncate at maxSentenceLength" taggedAs SlowTest in {

    val note = goldenNotes.maxBy(_.inputIds.head.length)
    val model = tokenClassifier.getModelIfNotSet
    val sentence = TokenizedSentence(
      note.words.map(word => IndexedToken(word.w, word.s16, word.e16 - 1)).toArray,
      0)
    val pieces = model.tokenizeWithAlignment(Seq(sentence), 512, caseSensitive = true).head.tokens
    // number of words whose first piece is within the first 14 pieces (16 minus [CLS] and [SEP])
    val expectedLabels = pieces.take(14).count(_.isWordStart)

    val truncating = ModernBertForTokenClassification
      .load("./tmp_modernbertfortoken_model")
      .setInputCols(Array("token", "document"))
      .setOutputCol("label")
      .setMaxSentenceLength(16)

    val labels = collectLabels(truncating.transform(toDataFrame(Seq(note))))(note.id)
    assert(expectedLabels < note.words.length)
    assert(labels.length == expectedLabels)
    assert(labels.map(_.begin) == note.words.take(expectedLabels).map(_.s16))
  }

  "ModernBertForTokenClassification" should "predict the same tags with OpenVINO" taggedAs SlowTest in {

    assume(modelPath.isDefined, "MODERNBERT_TOKEN_CLASSIFIER_PATH is not set")
    // sentences with a real [PAD] token are included if their reference is available
    val notes = goldenNotes.take(8) ++ padCasesPath.map(readNotes).getOrElse(Seq.empty)

    val openvinoClassifier = ModernBertForTokenClassification
      .loadSavedModel(modelPath.get, ResourceHelper.spark, useOpenvino = true)
      .setInputCols(Array("token", "document"))
      .setOutputCol("label")
      .setMaxSentenceLength(512)

    val data = toDataFrame(notes)
    val labels = collectLabels(openvinoClassifier.transform(data))
    notes.foreach { note =>
      assert(labels(note.id).map(_.result) == note.words.map(_.tag), s"for ${note.id}")
    }

    Benchmark.time("Time to save ModernBertForTokenClassification OpenVINO model") {
      openvinoClassifier.write.overwrite().save("./tmp_modernbertfortoken_openvino_model")
    }

    val loadedModel =
      ModernBertForTokenClassification.load("./tmp_modernbertfortoken_openvino_model")
    assert(loadedModel.getEngine == "openvino")

    val loaded = collectLabels(loadedModel.transform(data))
    assert(loaded.nonEmpty)
    assert(loaded == labels)
  }
}
