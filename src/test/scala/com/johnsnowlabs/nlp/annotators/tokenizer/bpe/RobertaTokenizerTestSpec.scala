/*
 * Copyright 2017-2022 John Snow Labs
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

package com.johnsnowlabs.nlp.annotators.tokenizer.bpe

import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class RobertaTokenizerTestSpec extends AnyFlatSpec with BpeTokenizerBehaviours {
  val vocab: Map[String, Int] =
    Array(
      "<s>",
      "</s>",
      "<mask>",
      "ĠI",
      "Ġunamb",
      "ig",
      "ou",
      "os",
      "ly",
      "Ġgood",
      "Ġ3",
      "ĠAs",
      "d",
      "Ġ!",
      "<unk>",
      "<pad>",
      "I").zipWithIndex.toMap

  val merges: Map[(String, String), Int] = Array(
    "o u",
    "l y",
    "Ġ g",
    "a m",
    "i g",
    "Ġ u",
    "o d",
    "u n",
    "o s",
    "Ġg o",
    "Ġu n",
    "o od",
    "A s",
    "m b",
    "g o",
    "o o",
    "n a",
    "am b",
    "s l",
    "n am",
    "b i",
    "b ig",
    "u o",
    "s d",
    "Ġun amb",
    "Ġgo od",
    "Ġ 3").map(_.split(" ")).map { case Array(c1, c2) => (c1, c2) }.zipWithIndex.toMap

  override val modelType = "roberta"

  override val replaceCharBeforeAssertion: Some[String] = Some("Ġ")

  "RobertaTokenizer" should behave like correctBpeTokenizer(
    text = "I unambigouosly good 3Asd!",
    Array("I", "Ġunamb", "ig", "ou", "os", "ly", "Ġgood", "Ġ3", "As", "d", "!"),
    Array(16, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13))

  "RobertaTokenizer" should behave like correctBpeTokenizerWithAddedPrefixSpace(
    text = "I unambigouosly good 3Asd!",
    Array("I", "Ġunamb", "ig", "ou", "os", "ly", "Ġgood", "Ġ3", "As", "d", "!"),
    Array(3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13))

  it should behave like correctBpeTokenizerInFringeSituations()

  it should behave like correctBpeTokenizerSpecialTokens(
    text = "I unambigouosly <mask> good 3Asd <mask>",
    expected =
      Array("I", "Ġunamb", "ig", "ou", "os", "ly", "<mask>", "Ġgood", "Ġ3", "As", "d", "<mask>"),
    expectedIds = Array(16, 4, 5, 6, 7, 8, 2, 9, 10, 11, 12, 2))

  it should "encode leading, trailing, consecutive, and standalone special tokens" taggedAs FastTest in {
    val tokenizer = BpeTokenizer.forModel(modelType, merges, vocab)

    val cases = Seq(
      ("<mask> good 3Asd", Array("<mask>", "Ġgood", "Ġ3", "As", "d"), Array(2, 9, 10, 11, 12)),
      ("I good <mask>", Array("I", "Ġgood", "<mask>"), Array(16, 9, 2)),
      ("I <mask><mask> good", Array("I", "<mask>", "<mask>", "Ġgood"), Array(16, 2, 2, 9)),
      ("<mask>", Array("<mask>"), Array(2)))

    for ((text, expected, expectedIds) <- cases) {
      val (_, encoded) = tokenizeAndEncode(tokenizer, text)
      assertEncodedCorrectly(text, encoded, expected, expectedIds)
    }
  }

  it should "split singleWord special tokens safely at empty boundaries" taggedAs FastTest in {
    class ExposedRobertaSplitter
        extends RobertaTokenizer(
          merges,
          vocab,
          SpecialTokens.getSpecialTokensForModel(modelType, vocab),
          padWithSequenceTokens = false) {
      def split(token: SpecialToken, text: String): Seq[String] =
        splitOnSpecialToken(token, text).toSeq
    }
    val splitter = new ExposedRobertaSplitter
    val singleWordMask = SpecialToken("<mask>", vocab("<mask>"), singleWord = true)

    assert(splitter.split(singleWordMask, "<mask>a") == Seq("<mask>", "a"))
    assert(splitter.split(singleWordMask, "a<mask>") == Seq("a", "<mask>"))
    assert(splitter.split(singleWordMask, "a<mask><mask>l") == Seq("a", "<mask>", "<mask>", "l"))
    assert(splitter.split(singleWordMask, "a <mask> l") == Seq("a ", "<mask>", " l"))
  }
}
