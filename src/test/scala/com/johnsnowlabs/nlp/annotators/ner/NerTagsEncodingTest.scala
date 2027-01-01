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

package com.johnsnowlabs.nlp.annotators.ner

import com.johnsnowlabs.nlp.Annotation
import com.johnsnowlabs.nlp.annotators.common.{Annotated, IndexedTaggedWord, TaggedSentence}
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class NerTagsEncodingTest extends AnyFlatSpec {

  private def taggedSentence(
      words: Seq[String],
      tags: Seq[String]): Annotated.NerTaggedSentence = {
    var offset = 0
    val indexed = words.zip(tags).map { case (word, tag) =>
      val begin = offset
      val end = begin + word.length - 1
      offset += word.length + 1
      IndexedTaggedWord(word, tag, begin, end)
    }.toArray
    TaggedSentence(indexed)
  }

  private def entities(
      words: Seq[String],
      tags: Seq[String],
      format: String = "IOB2",
      nerHasNoSchema: Boolean = false,
      includeNoneEntities: Boolean = false,
      originalOffset: Boolean = true): Seq[(String, String)] = {
    val text = words.mkString(" ")
    val doc = Annotation("document", 0, text.length - 1, text, Map())
    NerTagsEncoding
      .fromIOB(
        taggedSentence(words, tags),
        doc,
        nerHasNoSchema = nerHasNoSchema,
        includeNoneEntities = includeNoneEntities,
        format = format,
        originalOffset = originalOffset)
      .map(entity => (entity.entity, entity.text))
  }

  behavior of "NerTagsEncoding.fromIOB"

  it should "flush the current entity when an I- tag switches type" taggedAs FastTest in {
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("B-PER", "I-LOC", "I-LOC")) ==
        Seq(("PER", "Alice"), ("LOC", "Smith Paris")))
  }

  it should "open a new entity on an I- tag with no preceding B-" taggedAs FastTest in {
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("I-PER", "I-LOC", "I-LOC")) ==
        Seq(("PER", "Alice"), ("LOC", "Smith Paris")))
  }

  it should "keep consecutive same-type I- tags in one entity in IOB mode" taggedAs FastTest in {
    assert(
      entities(Seq("Alice", "Smith"), Seq("I-PER", "I-PER"), format = "IOB") ==
        Seq(("PER", "Alice Smith")))
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("I-PER", "I-LOC", "I-LOC"), format = "IOB") ==
        Seq(("PER", "Alice"), ("LOC", "Smith Paris")))
    assert(
      entities(Seq("Alice", "Alice", "Smith"), Seq("I-PER", "B-PER", "I-PER"), format = "IOB") ==
        Seq(("PER", "Alice"), ("PER", "Alice Smith")))
  }

  it should "handle repeated type switches between I- tags" taggedAs FastTest in {
    assert(
      entities(Seq("a", "b", "c", "d"), Seq("B-PER", "I-LOC", "I-PER", "I-PER")) ==
        Seq(("PER", "a"), ("LOC", "b"), ("PER", "c d")))
  }

  it should "preserve standard IOB2 and related modes" taggedAs FastTest in {
    assert(
      entities(Seq("Alice", "Smith", "lives", "in", "Paris"),
        Seq("B-PER", "I-PER", "O", "O", "B-LOC")) ==
        Seq(("PER", "Alice Smith"), ("LOC", "Paris")))
    assert(
      entities(Seq("Alice", "Smith"), Seq("B-PER", "B-PER")) ==
        Seq(("PER", "Alice"), ("PER", "Smith")))
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("PER", "PER", "LOC"), nerHasNoSchema = true) ==
        Seq(("PER", "Alice Smith Paris")))
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("B-PER", "O", "B-LOC"),
        includeNoneEntities = true) ==
        Seq(("PER", "Alice"), ("O", "Smith"), ("LOC", "Paris")))
    assert(
      entities(Seq("Alice", "Smith", "Paris"), Seq("B-PER", "I-LOC", "I-LOC"),
        originalOffset = false) ==
        Seq(("PER", "Alice"), ("LOC", "Smith")))
    assert(entities(Seq(), Seq()) == Seq())
    assert(entities(Seq("hello"), Seq("O")) == Seq())
  }

}
