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
package com.johnsnowlabs.client.gcp

import com.google.api.client.http.javanet.NetHttpTransport
import com.google.api.gax.httpjson.HttpJsonConscryptUtils
import com.google.cloud.NoCredentials
import com.google.cloud.http.HttpTransportOptions
import com.google.cloud.storage.{BlobInfo, Storage, StorageOptions}
import com.johnsnowlabs.tags.FastTest
import com.sun.net.httpserver.{HttpExchange, HttpHandler, HttpsConfigurator, HttpsServer}
import org.conscrypt.Conscrypt
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, File, InputStream}
import java.net.{InetSocketAddress, URLClassLoader}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths}
import java.security.KeyStore
import java.util.concurrent.TimeUnit
import java.util.zip.GZIPInputStream
import javax.net.ssl.{
  KeyManagerFactory,
  SSLContext,
  SSLSocket,
  SSLSocketFactory,
  TrustManagerFactory
}
import scala.collection.JavaConverters._

class GCPStorageClientTestSpec extends AnyFlatSpec with Matchers {

  private val testBucket = "test-bucket"
  private val fixtureObjectName = "fixture.txt"
  private val fixturePayload = "hello-gcs-2-82-0"
  private val uploadedObjectName = "uploaded.txt"
  private val uploadedPayload = "uploaded-via-https"
  private val keystorePassword = "changeit"

  "GCPGateway" should "reject empty or null projectId on write paths while allowing project-less bucket checks" taggedAs FastTest in {
    val emptyGateway = new GCPGateway("")
    val nullGateway = new GCPGateway(null)
    val payload = new ByteArrayInputStream(Array.emptyByteArray)

    assertThrows[UnsupportedOperationException] {
      emptyGateway.copyFileToBucket(testBucket, fixtureObjectName, payload)
    }

    assertThrows[UnsupportedOperationException] {
      nullGateway.copyFileToBucket(testBucket, fixtureObjectName, payload)
    }

    GCPGateway
      .buildStorageOptionsBuilder("")
      .setCredentials(NoCredentials.getInstance())
      .build() should not be null
    GCPGateway
      .buildStorageOptionsBuilder(null)
      .setCredentials(NoCredentials.getInstance())
      .build() should not be null
  }

  it should "detect incompatible Conscrypt automatically and switch to JDK TLS transport only when needed" taggedAs FastTest in {
    GCPGateway.isIncompatibleConscryptLoaded() shouldBe false

    val missingConscryptLoader = new ClassLoader(null) {}
    GCPGateway.isIncompatibleConscryptLoaded(missingConscryptLoader) shouldBe false

    val defaultOptions =
      GCPGateway
        .buildStorageOptionsBuilder("test-project")
        .setCredentials(NoCredentials.getInstance())
        .build()
    val (defaultFactory, defaultUsesConscrypt) =
      LoopbackHttpsGcsProbe.inspectDefaultTransportSslFactory(defaultOptions)
    defaultFactory shouldBe "com.google.api.client.http.javanet.ConfigurableSSLSocketFactory"
    defaultUsesConscrypt shouldBe true

    val fallbackOptions =
      GCPGateway
        .buildStorageOptionsBuilder("test-project", useJdkTlsFallback = true)
        .setCredentials(NoCredentials.getInstance())
        .build()
    val (fallbackFactory, fallbackUsesConscrypt) =
      LoopbackHttpsGcsProbe.inspectDefaultTransportSslFactory(fallbackOptions)
    fallbackFactory shouldBe "jdk-default"
    fallbackUsesConscrypt shouldBe false
  }

  "Google Cloud Storage 2.82.0 stack" should "resolve HttpJsonConscryptUtils and Conscrypt.setNamedGroups" taggedAs FastTest in {
    val gaxUtilsClass = Class.forName("com.google.api.gax.httpjson.HttpJsonConscryptUtils")
    gaxUtilsClass should not be null

    val conscryptClass = Class.forName("org.conscrypt.Conscrypt")
    val setNamedGroupsMethod =
      conscryptClass.getMethod("setNamedGroups", classOf[SSLSocket], classOf[Array[String]])
    setNamedGroupsMethod should not be null
  }

  it should "complete default-transport HTTPS list, read, and upload using Conscrypt and distinguish JDK TLS fallback" taggedAs FastTest in {
    withLoopbackHttpsServer { (keystorePath, endpoint, mockHandler) =>
      val defaultResult = runIsolatedHttpsProbe(
        keystorePath,
        keystorePassword,
        endpoint,
        testBucket,
        fixtureObjectName,
        uploadedObjectName,
        uploadedPayload,
        extraJvmProps = Seq.empty)

      withClue(
        s"Default HTTPS probe failed (exit=${defaultResult.exitCode}):\n${defaultResult.output}\n") {
        defaultResult.exitCode shouldBe 0
      }

      val defaultFields = parseKeyValueLines(defaultResult.output)
      defaultFields.get("CONSCRYPT_PROVIDER") shouldBe Some("Conscrypt")
      defaultFields.get("TRANSPORT_SSL_FACTORY") shouldBe Some(
        "com.google.api.client.http.javanet.ConfigurableSSLSocketFactory")
      defaultFields.get("USES_CONSCRYPT_FACTORY") shouldBe Some("true")
      defaultFields.get("CONSCRYPT_ORIGIN") should not be empty
      defaultFields.get("GAX_ORIGIN") should not be empty
      defaultFields.get("LIST") shouldBe Some(fixtureObjectName)
      defaultFields.get("READ") shouldBe Some(fixturePayload)
      defaultFields.get("WRITE") shouldBe Some(uploadedObjectName)
      mockHandler.lastUploadedName shouldBe Some(uploadedObjectName)
      mockHandler.lastUploadedPayload shouldBe Some(uploadedPayload)

      val fallbackResult = runIsolatedHttpsProbe(
        keystorePath,
        keystorePassword,
        endpoint,
        testBucket,
        fixtureObjectName,
        uploadedObjectName,
        uploadedPayload,
        extraJvmProps = Seq("-Dcom.google.api.gax.httpjson.disableConscrypt=true"))

      withClue(
        s"Opt-out fallback probe failed (exit=${fallbackResult.exitCode}):\n${fallbackResult.output}\n") {
        fallbackResult.exitCode shouldBe 0
      }

      val fallbackFields = parseKeyValueLines(fallbackResult.output)
      fallbackFields.get("CONSCRYPT_PROVIDER") shouldBe Some("none")
      fallbackFields.get("USES_CONSCRYPT_FACTORY") shouldBe Some("false")
    }
  }

  it should "auto-select JDK TLS fallback in GCPGateway when loaded Conscrypt lacks setNamedGroups and support empty/null project listing" taggedAs FastTest in {
    val stubDir = Files.createTempDirectory("incompatible-conscrypt-stub-")
    try {
      compileIncompatibleConscryptStub(stubDir)

      val stubLoader = new URLClassLoader(Array(stubDir.toUri.toURL), null)
      try {
        GCPGateway.isIncompatibleConscryptLoaded(stubLoader) shouldBe true
      } finally {
        stubLoader.close()
      }

      withLoopbackHttpsServer { (keystorePath, endpoint, mockHandler) =>
        val fallbackResult = runIsolatedHttpsProbe(
          keystorePath,
          keystorePassword,
          endpoint,
          testBucket,
          fixtureObjectName,
          uploadedObjectName,
          uploadedPayload,
          extraJvmProps = Seq("-Dsparknlp.test.useGatewayAutoBuilder=true"),
          prependClasspath = Seq(stubDir.toAbsolutePath.toString))

        withClue(
          s"Auto-fallback probe failed (exit=${fallbackResult.exitCode}):\n${fallbackResult.output}\n") {
          fallbackResult.exitCode shouldBe 0
        }

        val fields = parseKeyValueLines(fallbackResult.output)
        fields.get("INCOMPATIBLE_DETECTED") shouldBe Some("true")
        fields.get("TRANSPORT_SSL_FACTORY") shouldBe Some("jdk-default")
        fields.get("USES_CONSCRYPT_FACTORY") shouldBe Some("false")
        fields.get("LIST") shouldBe Some(fixtureObjectName)
        fields.get("LIST_EMPTY_PROJECT") shouldBe Some(fixtureObjectName)
        fields.get("LIST_NULL_PROJECT") shouldBe Some(fixtureObjectName)
        fields.get("READ") shouldBe Some(fixturePayload)
        fields.get("WRITE") shouldBe Some(uploadedObjectName)
        mockHandler.lastUploadedName shouldBe Some(uploadedObjectName)
        mockHandler.lastUploadedPayload shouldBe Some(uploadedPayload)
      }
    } finally {
      deleteRecursively(stubDir)
    }
  }

  it should "reject multipart uploads that omit the object name" taggedAs FastTest in {
    val boundary = "test-boundary"
    val bodyWithoutName =
      s"--$boundary\r\nContent-Type: application/json\r\n\r\n{}\r\n" +
        s"--$boundary\r\nContent-Type: application/octet-stream\r\n\r\n$uploadedPayload\r\n" +
        s"--$boundary--\r\n"

    MultipartUploadParser.parse(
      s"multipart/related; boundary=$boundary",
      bodyWithoutName) shouldBe None

    val validBody =
      s"""--$boundary\r\nContent-Type: application/json\r\n\r\n{"name":"$uploadedObjectName"}\r\n""" +
        s"--$boundary\r\nContent-Type: application/octet-stream\r\n\r\n$uploadedPayload\r\n" +
        s"--$boundary--\r\n"

    MultipartUploadParser.parse(
      s"multipart/related; boundary=$boundary",
      validBody) shouldBe Some(ParsedUpload(uploadedObjectName, uploadedPayload))
  }

  it should "enforce process timeouts even when a child keeps stdout open" taggedAs FastTest in {
    val marker = "STALL_MARKER_READY"
    val command = Seq(
      resolveJdkTool("java"),
      "-cp",
      resolveRuntimeClasspath(),
      StallingTestChild.getClass.getName.stripSuffix("$"),
      marker)

    val startNanos = System.nanoTime()
    val error = intercept[IllegalStateException] {
      SubprocessRunner.execute(command, timeoutSeconds = 1)
    }
    val elapsedSeconds = TimeUnit.NANOSECONDS.toSeconds(System.nanoTime() - startNanos)

    error.getMessage should include("timed out")
    error.getMessage should include(marker)
    elapsedSeconds should be < 10L
  }

  private def withLoopbackHttpsServer(
      testBody: (Path, String, LoopbackGcsHandler) => Unit): Unit = {
    val tempDir = Files.createTempDirectory("gcs-https-loopback-")
    val keystorePath = tempDir.resolve("loopback.p12")
    var server: HttpsServer = null

    try {
      generateSelfSignedKeystore(keystorePath, keystorePassword)
      val sslContext = createSslContext(keystorePath, keystorePassword)
      val mockHandler = new LoopbackGcsHandler(testBucket, fixtureObjectName, fixturePayload)
      server = startHttpsServer(sslContext, mockHandler)
      val endpoint = s"https://127.0.0.1:${server.getAddress.getPort}"
      testBody(keystorePath, endpoint, mockHandler)
    } finally {
      if (server != null) {
        server.stop(0)
      }
      Files.deleteIfExists(keystorePath)
      Files.deleteIfExists(tempDir)
    }
  }

  private def parseKeyValueLines(output: String): Map[String, String] =
    output.linesIterator.flatMap { line =>
      val idx = line.indexOf('=')
      if (idx > 0) Some(line.substring(0, idx) -> line.substring(idx + 1))
      else None
    }.toMap

  private def resolveJdkTool(toolName: String): String = {
    val javaHome = Paths.get(System.getProperty("java.home"))
    val candidates = Seq(
      javaHome.resolve("bin").resolve(toolName),
      javaHome.resolve("bin").resolve(s"$toolName.exe"),
      javaHome.getParent.resolve("bin").resolve(toolName),
      javaHome.getParent.resolve("bin").resolve(s"$toolName.exe"))
    candidates
      .find(Files.isExecutable)
      .map(_.toAbsolutePath.toString)
      .getOrElse(throw new IllegalStateException(s"Unable to locate JDK tool: $toolName"))
  }

  private def generateSelfSignedKeystore(keystorePath: Path, password: String): Unit = {
    val command = Seq(
      resolveJdkTool("keytool"),
      "-genkeypair",
      "-alias",
      "localhost",
      "-keyalg",
      "RSA",
      "-keysize",
      "2048",
      "-validity",
      "1",
      "-dname",
      "CN=localhost",
      "-ext",
      "san=dns:localhost,ip:127.0.0.1",
      "-storetype",
      "PKCS12",
      "-keystore",
      keystorePath.toAbsolutePath.toString,
      "-storepass",
      password,
      "-keypass",
      password)

    val result = SubprocessRunner.execute(command, timeoutSeconds = 30)
    if (result.exitCode != 0) {
      throw new IllegalStateException(
        s"keytool failed (exit=${result.exitCode}): ${result.output}")
    }
  }

  private def createSslContext(keystorePath: Path, password: String): SSLContext = {
    val keyStore = KeyStore.getInstance("PKCS12")
    val stream = Files.newInputStream(keystorePath)
    try {
      keyStore.load(stream, password.toCharArray)
    } finally {
      stream.close()
    }

    val keyManagerFactory = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm)
    keyManagerFactory.init(keyStore, password.toCharArray)

    val trustManagerFactory =
      TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm)
    trustManagerFactory.init(keyStore)

    val sslContext = SSLContext.getInstance("TLS")
    sslContext.init(keyManagerFactory.getKeyManagers, trustManagerFactory.getTrustManagers, null)
    sslContext
  }

  private def startHttpsServer(sslContext: SSLContext, handler: HttpHandler): HttpsServer = {
    val server = HttpsServer.create(new InetSocketAddress("127.0.0.1", 0), 0)
    server.setHttpsConfigurator(new HttpsConfigurator(sslContext))
    server.createContext("/", handler)
    server.setExecutor(null)
    server.start()
    server
  }

  private def compileIncompatibleConscryptStub(outputDir: Path): Unit = {
    val srcDir = outputDir.resolve("src/org/conscrypt")
    Files.createDirectories(srcDir)
    val srcFile = srcDir.resolve("Conscrypt.java")
    Files.write(
      srcFile,
      "package org.conscrypt;\npublic final class Conscrypt {}\n".getBytes(
        StandardCharsets.UTF_8))

    val command = Seq(
      resolveJdkTool("javac"),
      "-proc:none",
      "-d",
      outputDir.toAbsolutePath.toString,
      srcFile.toAbsolutePath.toString)
    val result = SubprocessRunner.execute(command, timeoutSeconds = 30)
    if (result.exitCode != 0) {
      throw new IllegalStateException(
        s"javac failed for Conscrypt stub (exit=${result.exitCode}): ${result.output}")
    }
  }

  private def deleteRecursively(root: Path): Unit = {
    if (Files.exists(root)) {
      val stream = Files.walk(root)
      val paths =
        try {
          stream.iterator().asScala.toVector.reverse
        } finally {
          stream.close()
        }
      paths.foreach(Files.deleteIfExists)
    }
  }

  private def runIsolatedHttpsProbe(
      trustStorePath: Path,
      trustStorePassword: String,
      endpoint: String,
      bucket: String,
      readObjectName: String,
      writeObjectName: String,
      writePayload: String,
      extraJvmProps: Seq[String],
      prependClasspath: Seq[String] = Seq.empty): ProcessResult = {
    val fullClasspath =
      (prependClasspath :+ resolveRuntimeClasspath()).mkString(File.pathSeparator)
    val command = Seq(
      resolveJdkTool("java"),
      s"-Djavax.net.ssl.trustStore=${trustStorePath.toAbsolutePath}",
      s"-Djavax.net.ssl.trustStorePassword=$trustStorePassword",
      "-Djavax.net.ssl.trustStoreType=PKCS12") ++
      extraJvmProps ++
      Seq(
        "-cp",
        fullClasspath,
        LoopbackHttpsGcsProbe.getClass.getName.stripSuffix("$"),
        endpoint,
        bucket,
        readObjectName,
        writeObjectName,
        writePayload)

    SubprocessRunner.execute(command, timeoutSeconds = 60)
  }

  private def resolveRuntimeClasspath(): String = {
    val entries = scala.collection.mutable.LinkedHashSet.empty[String]
    var loader = getClass.getClassLoader
    while (loader != null) {
      loader match {
        case urlLoader: URLClassLoader =>
          urlLoader.getURLs.foreach { url =>
            if (url.getProtocol == "file") {
              entries += Paths.get(url.toURI).toAbsolutePath.toString
            }
          }
        case _ =>
      }
      loader = loader.getParent
    }
    if (entries.nonEmpty) entries.mkString(File.pathSeparator)
    else System.getProperty("java.class.path")
  }
}

private case class ProcessResult(exitCode: Int, output: String)

private object SubprocessRunner {
  private val maxOutputBytes = 65536

  def execute(command: Seq[String], timeoutSeconds: Long): ProcessResult = {
    val outputFile = Files.createTempFile("gcs-test-proc-", ".log")
    var process: Process = null
    try {
      process = new ProcessBuilder(command.asJava)
        .redirectErrorStream(true)
        .redirectOutput(outputFile.toFile)
        .start()
      process.getOutputStream.close()

      val finished = process.waitFor(timeoutSeconds, TimeUnit.SECONDS)
      if (!finished) {
        terminateProcess(process)
        val output = readBoundedUtf8(outputFile)
        throw new IllegalStateException(
          s"Process timed out after ${timeoutSeconds}s: ${command.head}\n$output")
      }
      ProcessResult(process.exitValue(), readBoundedUtf8(outputFile))
    } finally {
      if (process != null && process.isAlive) {
        terminateProcess(process)
      }
      Files.deleteIfExists(outputFile)
    }
  }

  private def terminateProcess(process: Process): Unit = {
    process.destroyForcibly()
    process.waitFor(5, TimeUnit.SECONDS)
    ()
  }

  private def readBoundedUtf8(path: Path): String = {
    val stream = Files.newInputStream(path)
    try {
      StreamIo.readUtf8(stream, maxOutputBytes)
    } finally {
      stream.close()
    }
  }
}

private object StreamIo {
  def readUtf8(stream: InputStream, maxBytes: Int = Int.MaxValue): String = {
    val buffer = new ByteArrayOutputStream()
    val chunk = new Array[Byte](4096)
    var remaining = maxBytes
    var read = stream.read(chunk, 0, Math.min(chunk.length, remaining))
    while (read != -1 && remaining > 0) {
      buffer.write(chunk, 0, read)
      remaining -= read
      read =
        if (remaining > 0) stream.read(chunk, 0, Math.min(chunk.length, remaining))
        else -1
    }
    new String(buffer.toByteArray, StandardCharsets.UTF_8)
  }
}

private case class ParsedUpload(objectName: String, payload: String)

private object MultipartUploadParser {
  private val boundaryPattern = """(?i)boundary="?([^";\s]+)"?""".r
  private val jsonNamePattern = """"name"\s*:\s*"([^"]+)"""".r

  def parse(contentType: String, body: String): Option[ParsedUpload] = {
    for {
      boundaryMatch <- boundaryPattern.findFirstMatchIn(contentType)
      boundary = boundaryMatch.group(1)
      parts = splitParts(body, boundary)
      if parts.size >= 2
      metadataBody <- extractPartBody(parts.head)
      nameMatch <- jsonNamePattern.findFirstMatchIn(metadataBody)
      mediaBody <- extractPartBody(parts(1))
    } yield ParsedUpload(nameMatch.group(1), mediaBody)
  }

  private def splitParts(body: String, boundary: String): Seq[String] = {
    val delimiter = s"--$boundary"
    body
      .split(java.util.regex.Pattern.quote(delimiter))
      .toSeq
      .drop(1)
      .takeWhile(part => !part.startsWith("--"))
      .map(stripTrailingCrlf)
  }

  private def extractPartBody(part: String): Option[String] = {
    val separator = "\r\n\r\n"
    val idx = part.indexOf(separator)
    if (idx >= 0) Some(part.substring(idx + separator.length))
    else None
  }

  private def stripTrailingCrlf(value: String): String =
    if (value.endsWith("\r\n")) value.dropRight(2)
    else if (value.endsWith("\n")) value.dropRight(1)
    else value
}

private class LoopbackGcsHandler(bucket: String, fixtureName: String, fixtureContent: String)
    extends HttpHandler {

  @volatile var lastUploadedName: Option[String] = None
  @volatile var lastUploadedPayload: Option[String] = None

  override def handle(exchange: HttpExchange): Unit = {
    val method = exchange.getRequestMethod
    val path = exchange.getRequestURI.getPath
    val query = Option(exchange.getRequestURI.getQuery).getOrElse("")
    val contentTypeHeader =
      Option(exchange.getRequestHeaders.getFirst("Content-Type")).getOrElse("")
    val requestBody = decodeRequestBody(exchange)

    val (statusCode, contentType, responseBytes) = (method, path) match {
      case ("GET", p) if p == s"/storage/v1/b/$bucket/o" =>
        val json =
          s"""{"kind":"storage#objects","items":[${objectMetadataJson(
              fixtureName,
              fixtureContent.length)}]}"""
        (200, "application/json; charset=UTF-8", json.getBytes(StandardCharsets.UTF_8))

      case ("GET", p) if p == s"/download/storage/v1/b/$bucket/o/$fixtureName" =>
        (200, "application/octet-stream", fixtureContent.getBytes(StandardCharsets.UTF_8))

      case ("GET", p)
          if p == s"/storage/v1/b/$bucket/o/$fixtureName" && query.contains("alt=media") =>
        (200, "application/octet-stream", fixtureContent.getBytes(StandardCharsets.UTF_8))

      case ("GET", p) if p == s"/storage/v1/b/$bucket/o/$fixtureName" =>
        val json = objectMetadataJson(fixtureName, fixtureContent.length)
        (200, "application/json; charset=UTF-8", json.getBytes(StandardCharsets.UTF_8))

      case ("POST", p) if p == s"/upload/storage/v1/b/$bucket/o" =>
        MultipartUploadParser.parse(contentTypeHeader, requestBody) match {
          case Some(ParsedUpload(objectName, payload)) =>
            lastUploadedName = Some(objectName)
            lastUploadedPayload = Some(payload)
            val json = objectMetadataJson(objectName, payload.length)
            (200, "application/json; charset=UTF-8", json.getBytes(StandardCharsets.UTF_8))
          case None =>
            (
              400,
              "application/json; charset=UTF-8",
              """{"error":{"code":400,"message":"Missing upload object name"}}""".getBytes(
                StandardCharsets.UTF_8))
        }

      case _ =>
        (
          404,
          "application/json; charset=UTF-8",
          """{"error":{"code":404}}""".getBytes(StandardCharsets.UTF_8))
    }

    exchange.getResponseHeaders.set("Content-Type", contentType)
    exchange.sendResponseHeaders(statusCode, responseBytes.length.toLong)
    val responseStream = exchange.getResponseBody
    try {
      responseStream.write(responseBytes)
    } finally {
      responseStream.close()
    }
  }

  private def objectMetadataJson(name: String, size: Int): String =
    s"""{"kind":"storage#object","id":"$bucket/$name/1","bucket":"$bucket",""" +
      s""""name":"$name","generation":"1","metageneration":"1","size":"$size"}"""

  private def decodeRequestBody(exchange: HttpExchange): String = {
    val encoding =
      Option(exchange.getRequestHeaders.getFirst("Content-Encoding")).getOrElse("")
    val rawStream = exchange.getRequestBody
    val stream =
      if (encoding.equalsIgnoreCase("gzip")) new GZIPInputStream(rawStream)
      else rawStream
    try {
      StreamIo.readUtf8(stream)
    } finally {
      stream.close()
    }
  }
}

object StallingTestChild {
  def main(args: Array[String]): Unit = {
    println(args.headOption.getOrElse("STALL"))
    System.out.flush()
    Thread.sleep(60000L)
  }
}

object LoopbackHttpsGcsProbe {

  def main(args: Array[String]): Unit = {
    val endpoint = args(0)
    val bucket = args(1)
    val readObjectName = args(2)
    val writeObjectName = args(3)
    val writePayload = args(4)

    val useGatewayAutoBuilder =
      java.lang.Boolean.getBoolean("sparknlp.test.useGatewayAutoBuilder")
    val incompatibleDetected = GCPGateway.isIncompatibleConscryptLoaded()
    val optionsBuilder =
      if (useGatewayAutoBuilder) {
        GCPGateway.buildStorageOptionsBuilder("test-project")
      } else {
        StorageOptions.newBuilder().setProjectId("test-project")
      }
    val options = optionsBuilder
      .setHost(endpoint)
      .setCredentials(NoCredentials.getInstance())
      .build()

    val (sslFactoryName, usesConscryptFactory) = inspectDefaultTransportSslFactory(options)

    val storage: Storage = options.getService
    val listedNames = storage
      .list(bucket, Storage.BlobListOption.prefix(readObjectName))
      .iterateAll()
      .asScala
      .map(_.getName)
      .mkString(",")

    val downloadedBytes = storage.readAllBytes(bucket, readObjectName)
    val downloadedText = new String(downloadedBytes, StandardCharsets.UTF_8)

    val createdBlob = storage.create(
      BlobInfo.newBuilder(bucket, writeObjectName).build(),
      writePayload.getBytes(StandardCharsets.UTF_8))

    println(s"INCOMPATIBLE_DETECTED=$incompatibleDetected")
    if (!useGatewayAutoBuilder) {
      val providerName = Option(HttpJsonConscryptUtils.getConscryptProvider())
        .map(_.getName)
        .getOrElse("none")
      println(s"CONSCRYPT_PROVIDER=$providerName")
      println(s"CONSCRYPT_ORIGIN=${codeOrigin(classOf[Conscrypt])}")
      println(s"GAX_ORIGIN=${codeOrigin(classOf[HttpJsonConscryptUtils])}")
    } else {
      val emptyProjectList = GCPGateway
        .buildStorageOptionsBuilder("")
        .setHost(endpoint)
        .setCredentials(NoCredentials.getInstance())
        .build()
        .getService
        .list(bucket, Storage.BlobListOption.prefix(readObjectName))
        .iterateAll()
        .asScala
        .map(_.getName)
        .mkString(",")
      val nullProjectList = GCPGateway
        .buildStorageOptionsBuilder(null)
        .setHost(endpoint)
        .setCredentials(NoCredentials.getInstance())
        .build()
        .getService
        .list(bucket, Storage.BlobListOption.prefix(readObjectName))
        .iterateAll()
        .asScala
        .map(_.getName)
        .mkString(",")
      println(s"LIST_EMPTY_PROJECT=$emptyProjectList")
      println(s"LIST_NULL_PROJECT=$nullProjectList")
    }
    println(s"TRANSPORT_SSL_FACTORY=$sslFactoryName")
    println(s"USES_CONSCRYPT_FACTORY=$usesConscryptFactory")
    println(s"LIST=$listedNames")
    println(s"READ=$downloadedText")
    println(s"WRITE=${createdBlob.getName}")
  }

  private[gcp] def inspectDefaultTransportSslFactory(
      options: StorageOptions): (String, Boolean) = {
    val transportOptions = options.getTransportOptions.asInstanceOf[HttpTransportOptions]
    val transport = transportOptions.getHttpTransportFactory.create()
    transport match {
      case netTransport: NetHttpTransport =>
        val factoryField = classOf[NetHttpTransport].getDeclaredField("sslSocketFactory")
        factoryField.setAccessible(true)
        Option(factoryField.get(netTransport).asInstanceOf[SSLSocketFactory]) match {
          case Some(factory) =>
            val delegateFactory = extractDelegateFactory(factory).getOrElse(factory)
            (factory.getClass.getName, Conscrypt.isConscrypt(delegateFactory))
          case None =>
            ("jdk-default", false)
        }
      case other =>
        (other.getClass.getName, false)
    }
  }

  private def extractDelegateFactory(factory: SSLSocketFactory): Option[SSLSocketFactory] = {
    try {
      val delegateField = factory.getClass.getDeclaredField("delegate")
      delegateField.setAccessible(true)
      Option(delegateField.get(factory)).collect { case f: SSLSocketFactory => f }
    } catch {
      case _: NoSuchFieldException => None
    }
  }

  private def codeOrigin(clazz: Class[_]): String =
    Option(clazz.getProtectionDomain)
      .flatMap(pd => Option(pd.getCodeSource))
      .flatMap(cs => Option(cs.getLocation))
      .map(_.toString)
      .getOrElse("unknown")
}
