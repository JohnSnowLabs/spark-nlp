package com.johnsnowlabs.ml.tensorflow.sentencepiece

import org.scalatest.flatspec.AnyFlatSpec
import com.johnsnowlabs.tags.FastTest
import java.nio.file.{Files, Paths}
import java.util.Arrays
import java.util.concurrent.{Callable, CountDownLatch, Executors, TimeUnit}

class SentencePieceWrapperLifecycleTest extends AnyFlatSpec {
  "SentencePieceWrapper" should "close native state when invalid serialized bytes fail to load" taggedAs FastTest in {
    val wrapper = new SentencePieceWrapper(Array.emptyByteArray)
    intercept[SentencePieceException](wrapper.getSppModel)
    intercept[SentencePieceException](wrapper.getSppModel)
    val invalid = Files.createTempFile("invalid-sentencepiece-", ".model")
    try {
      intercept[SentencePieceException](SentencePieceWrapper.read(invalid.toString))
    } finally Files.deleteIfExists(invalid)
  }

  it should "initialize once and encode distinct inputs concurrently" taggedAs FastTest in {
    // Synthetic CHAR ModelProto: <unk>, <s>, </s>, ▁, digits 0–9 and C, a, f, é.
    val path = getClass.getResource("/sentencepiece/tiny-char.model")
    val bytes = Files.readAllBytes(Paths.get(path.toURI))
    val wrapper = new SentencePieceWrapper(bytes)
    val serial = new SentencePieceWrapper(bytes).getSppModel
    val inputs = (0 until 8).map(i => s"Café $i")
    val expected = inputs.map(serial.encodeAsIds)
    val pool = Executors.newFixedThreadPool(8)
    val ready = new CountDownLatch(inputs.size)
    val start = new CountDownLatch(1)
    try {
      assert(expected.map(_.toSeq).distinct.size == inputs.size)
      val jobs = inputs.indices.map { i =>
        pool.submit(new Callable[SentencePieceProcessor] {
          override def call(): SentencePieceProcessor = {
            ready.countDown()
            start.await()
            val processor = wrapper.getSppModel
            (0 until 100).foreach { _ =>
              assert(Arrays.equals(processor.encodeAsIds(inputs(i)), expected(i)))
              assert(processor.bosId() == serial.bosId())
              assert(processor.eosId() == serial.eosId())
              assert(processor.unkId() == serial.unkId())
            }
            processor
          }
        })
      }
      assert(ready.await(30, TimeUnit.SECONDS))
      start.countDown()
      val loaded = jobs.map(_.get(60, TimeUnit.SECONDS))
      assert(loaded.forall(_ eq loaded.head))
    } finally {
      pool.shutdownNow()
      if (pool.awaitTermination(30, TimeUnit.SECONDS)) {
        serial.close()
        wrapper.getSppModel.close()
      }
    }
  }
}
