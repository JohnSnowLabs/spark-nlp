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

import com.google.protobuf.{ByteString, CodedOutputStream}
import com.johnsnowlabs.ml.tensorflow.sentencepiece.SentencePieceWrapper
import com.johnsnowlabs.ml.tensorflow.sign.ModelSignatureConstants
import com.johnsnowlabs.ml.tensorflow.{TensorflowWrapper, Variables}
import com.johnsnowlabs.nlp.ActivationFunction
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec
import org.tensorflow.Graph
import org.tensorflow.ndarray.Shape
import org.tensorflow.op.Ops
import org.tensorflow.op.core.Placeholder
import org.tensorflow.proto.framework.NodeDef
import org.tensorflow.types.family.TNumber
import org.tensorflow.types.{TFloat32, TInt32, TInt64, TString}

import java.io.ByteArrayOutputStream

class CamemBertClassificationTestSpec extends AnyFlatSpec {

  private val int32 = classOf[TInt32]
  private val int64 = classOf[TInt64]

  /** A graph without weights whose logits are `input_ids * attention_mask`. */
  private def classifier(
      idsType: Class[_ <: TNumber],
      maskType: Class[_ <: TNumber]): CamemBertClassification = {
    val graph = new Graph()
    val tf = Ops.create(graph)
    val anyShape = Placeholder.shape(Shape.of(-1, -1))
    val ids = tf.withName("input_ids").placeholder(idsType, anyShape)
    val mask = tf.withName("attention_mask").placeholder(maskType, anyShape)
    tf.withName("logits")
      .math
      .mul(tf.dtypes.cast(ids, classOf[TFloat32]), tf.dtypes.cast(mask, classOf[TFloat32]))
    // TensorflowWrapper restores the weights through these two
    val file = tf.withName("saver_filename").placeholder(classOf[TString])
    tf.withName("StatefulPartitionedCall_2").identity(file)

    new CamemBertClassification(
      Some(
        new TensorflowWrapper(
          Variables(Array(Array.empty[Byte]), Array.empty[Byte]),
          graph.toGraphDef.toByteArray)),
      None,
      None,
      new SentencePieceWrapper(
        sentencePieceModel("<unk>" -> 2, "<s>" -> 3, "</s>" -> 3, "a" -> 1)),
      tags = Map("negative" -> 0, "positive" -> 1),
      signatures = Some(
        Map(
          ModelSignatureConstants.InputIds.key -> "input_ids:0",
          ModelSignatureConstants.AttentionMask.key -> "attention_mask:0",
          ModelSignatureConstants.LogitsOutput.key -> "logits:0")))
  }

  /** The smallest SentencePiece ModelProto: only its pieces, each with a text and a type. */
  private def sentencePieceModel(pieces: (String, Int)*): Array[Byte] = {
    def message(write: CodedOutputStream => Unit): Array[Byte] = {
      val bytes = new ByteArrayOutputStream()
      val out = CodedOutputStream.newInstance(bytes)
      write(out)
      out.flush()
      bytes.toByteArray
    }
    message { model =>
      pieces.foreach { case (text, pieceType) =>
        val piece = message { out =>
          out.writeString(1, text)
          out.writeFloat(2, 0f)
          out.writeEnum(3, pieceType)
        }
        model.writeBytes(1, ByteString.copyFrom(piece))
      }
    }
  }

  // 4 is the padding id, so its mask is 0
  private val batch = Seq(Array(5, 6), Array(7, 4))
  private val logits = Seq(Array(5f, 6f), Array(7f, 0f))

  for ((idsType, maskType) <- Seq((int32, int32), (int64, int64), (int64, int32), (int32, int64)))
    "CamemBertClassification" should
      s"feed ${idsType.getSimpleName} token ids with a ${maskType.getSimpleName} mask" taggedAs FastTest in {
        val model = classifier(idsType, maskType)

        val scores = model.tagSequence(batch, ActivationFunction.softmax)

        assert(scores.map(_.toSeq).toSeq == logits.map(model.calculateSoftmax(_).toSeq))
      }

  it should "skip a placeholder node that has no dtype" taggedAs FastTest in {
    val graph = new Graph()
    val tf = Ops.create(graph)
    tf.withName("input_ids").placeholder(int64, Placeholder.shape(Shape.of(-1, -1)))
    val graphDef = graph.toGraphDef.toBuilder
      .addNode(NodeDef.newBuilder().setName("untyped").setOp("PlaceholderWithDefault"))
      .build()
    graph.close()

    val model = new CamemBertClassification(
      Some(
        new TensorflowWrapper(
          Variables(Array(Array.empty[Byte]), Array.empty[Byte]),
          graphDef.toByteArray)),
      None,
      None,
      new SentencePieceWrapper(
        sentencePieceModel("<unk>" -> 2, "<s>" -> 3, "</s>" -> 3, "a" -> 1)),
      tags = Map("negative" -> 0),
      signatures = None)

    assert(model.tfLongInputs == Set("input_ids"))
  }
}
