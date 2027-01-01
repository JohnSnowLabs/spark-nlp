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

package com.johnsnowlabs.ml.ai

import com.johnsnowlabs.nlp.annotators.common.{
  IndexedToken,
  TokenPiece,
  TokenizedSentence,
  WordpieceTokenizedSentence
}
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class RoBertaTestSpec extends AnyFlatSpec {

  /** Stands in for the model: a piece's embedding is its id. */
  private class PieceIdRoBerta extends RoBerta(None, None, None, 0, 2, 1) {
    override def tag(batch: Seq[Array[Int]]): Seq[Array[Array[Float]]] =
      batch.map(_.map(id => Array(id.toFloat)))
  }

  "RoBerta.predict" should "give one embedding per token when byte offsets run into the next token" taggedAs FastTest in {
    // "ééx a": é is two bytes, so the third piece of the first token starts at 4, like "a"
    val tokens = TokenizedSentence(Array(IndexedToken("ééx", 0, 2), IndexedToken("a", 4, 4)), 0)
    val pieces = WordpieceTokenizedSentence(
      Array(
        TokenPiece("é", "ééx", 10, isWordStart = true, 0, 1),
        TokenPiece("é", "ééx", 11, isWordStart = false, 2, 3),
        TokenPiece("x", "ééx", 12, isWordStart = false, 4, 4),
        TokenPiece("a", "a", 13, isWordStart = true, 4, 4)))

    val result = new PieceIdRoBerta()
      .predict(Seq(pieces), Seq(tokens), 1, 128, caseSensitive = true)

    assert(
      result.head.tokens.map(t => (t.token, t.embeddings.toSeq)).toSeq ==
        Seq("ééx" -> Seq(10f), "a" -> Seq(13f)))
  }
}
