import Dependencies.*
import M2Resolvers.m2Resolvers
import sbtassembly.MergeStrategy

lazy val selectedSparkBuildProfile =
  settingKey[String]("Selected Spark build profile").withRank(KeyRanks.Invisible)
lazy val selectedSparkBuildVariant =
  settingKey[String]("Selected Spark build variant").withRank(KeyRanks.Invisible)
lazy val selectedSparkVersion =
  settingKey[String]("Selected Spark compile or validation version").withRank(KeyRanks.Invisible)
lazy val selectedSparkArtifact =
  settingKey[String]("Selected Spark NLP artifact base name").withRank(KeyRanks.Invisible)

selectedSparkBuildProfile := sparkBuildProfile.id
selectedSparkBuildVariant := sparkBuildVariant.id
selectedSparkVersion := sparkVer
selectedSparkArtifact := sparkArtifactBaseName

name := sparkArtifactBaseName
moduleName := sparkArtifactBaseName

organization := "com.johnsnowlabs.nlp"

version := "7.0.1"

(ThisBuild / scalaVersion) := scalaVer

ThisBuild / javacOptions += "-proc:none"

//(ThisBuild / scalacOptions) += "-target:11"
(ThisBuild / javacOptions) ++= Seq("-source", "17", "-target", "17")

(ThisBuild / javaOptions) += "-Xmx4096m"
(ThisBuild / javaOptions) += "-XX:+UseG1GC"

scalacOptions ++= Seq("-unchecked", "-feature", "-deprecation", "-language:implicitConversions")

(Compile / doc / scalacOptions) ++= Seq(
  "-groups",
  "-doc-title",
  "Spark NLP " + version.value + " ScalaDoc",
  "-skip-packages",
  "com.johnsnowlabs.nlp.annotator:com.johnsnowlabs.nlp.base",
  "-nowarn")

(ThisBuild / scalafmtOnCompile) := true

Compile / doc / target := baseDirectory.value / "docs/api"

// exclude memory-intensive modules from coverage
coverageExcludedPackages := ".*nlp.embeddings.*;.*ml.tensorflow.*;.*nlp.annotators.classifier.dl.*;" +
  ".*nlp.annotators.seq2seq.*;.*ml.*"

(ThisBuild / resolvers) := m2Resolvers

lazy val analyticsDependencies = Seq(
  "org.apache.spark" %% "spark-core" % sparkVer % Provided,
  "org.apache.spark" %% "spark-mllib" % sparkVer % Provided)

lazy val testDependencies = Seq(
  "org.scalatest" %% "scalatest" % scalaTestVersion % "test",
  "org.scalatest" %% "scalatest-flatspec" % scalaTestVersion % "test",
  "org.scalatest" %% "scalatest-shouldmatchers" % scalaTestVersion % "test",
  "org.scala-lang.modules" %% "scala-collection-compat" % "2.7.0" % "test")

lazy val utilDependencies = Seq(
  typesafe,
  rocksdbjni,
  awsJavaSdkS3
    exclude ("com.fasterxml.jackson.core", "jackson-annotations")
    exclude ("com.fasterxml.jackson.core", "jackson-databind")
    exclude ("com.fasterxml.jackson.core", "jackson-core")
    exclude ("com.fasterxml.jackson.dataformat", "jackson-dataformat-cbor")
    exclude ("commons-configuration", "commons-configuration"),
  liblevenshtein
    exclude ("com.google.guava", "guava")
    exclude ("org.apache.commons", "commons-lang3")
    exclude ("com.google.code.findbugs", "annotations")
    exclude ("org.slf4j", "slf4j-api")
    exclude ("org.projectlombok", "lombok") // Java 11 Compatibility
    exclude ("com.google.protobuf", "protobuf-java") // TODO: Do any annotators depend on this?
    exclude ("com.google.protobuf", "protobuf-java-util"),
  gcpStorage
    exclude ("com.google.protobuf", "protobuf-java")
    exclude ("com.google.protobuf", "protobuf-java-util"),
  gcpStorage
    exclude ("com.fasterxml.jackson.core", "jackson-core")
    exclude ("com.fasterxml.jackson.dataformat", "jackson-dataformat-cbor"),
  greex,
  azureIdentity,
  azureStorage,
  jsoup,
  jakartaMail,
  angusMail,
  poiDocx
    exclude ("org.apache.logging.log4j", "log4j-api"),
  poiSchemas
    exclude ("org.apache.logging.log4j", "log4j-api"),
  scratchpad
    exclude ("org.apache.logging.log4j", "log4j-api"),
  pdfBox,
  flexmark,
  tagSoup,
  json4sNative,
  scalaParallelCollections)

lazy val typedDependencyParserDependencies = Seq(junit)

val tensorflowDependencies: Seq[sbt.ModuleID] =
  sparkBuildVariant.id match {
    case "gpu" => Seq(tensorflowGPU)
    case "silicon" => Seq(tensorflowM1)
    case "aarch64" => Seq(tensorflowLinuxAarch64)
    case "cpu" => Seq(tensorflowCPU)
  }

val onnxDependencies: Seq[sbt.ModuleID] =
  if (sparkBuildVariant.isGpu) Seq(onnxGPU) else Seq(onnxCPU)

val llamaCppDependencies =
  sparkBuildVariant.id match {
    case "gpu" => Seq(llamaCppGPU)
    case "silicon" => Seq(llamaCppSilicon)
    case "aarch64" => Seq(llamaCppAarch64)
    case "cpu" => Seq(llamaCppCPU)
  }

val openVinoDependencies: Seq[sbt.ModuleID] =
  sparkBuildVariant.id match {
    case "gpu" => Seq(openVinoGPU)
    case "silicon" => Seq(openVinoSilicon)
    case _ => Seq(openVinoCPU)
  }

lazy val mavenProps = settingKey[Unit]("workaround for Maven properties")

lazy val vectorStoreDependencies = Seq(
  pineconeScalaClient
    exclude ("com.fasterxml.jackson.core", "jackson-annotations")
    exclude ("com.fasterxml.jackson.core", "jackson-databind")
    exclude ("com.fasterxml.jackson.core", "jackson-core")
    exclude ("ch.qos.logback", "logback-classic")
    exclude ("ch.qos.logback", "logback-core")
)


lazy val root = (project in file("."))
  .settings(
    crossScalaVersions := supportedScalaVersions,
    libraryDependencies ++=
      analyticsDependencies ++
        testDependencies ++
        utilDependencies ++
        tensorflowDependencies ++
        onnxDependencies ++
        llamaCppDependencies ++
        vectorStoreDependencies ++
        openVinoDependencies ++
        typedDependencyParserDependencies,
    // TODO potentially improve this?
    mavenProps := {
      sys.props("javacpp.platform.extension") = if (sparkBuildVariant.isGpu) "-gpu" else ""
    })

(assembly / assemblyShadeRules) := Seq(
  ShadeRule.rename("org.apache.http.**" -> "org.apache.httpShaded@1").inAll,
  ShadeRule.rename("com.amazonaws.**" -> "com.amazonaws.ShadedByJSL@1").inAll)

(assembly / assemblyOption) := (assembly / assemblyOption).value.withIncludeScala(includeScala =
  false)

(assembly / assemblyMergeStrategy) := {
  case PathList("META-INF", "versions", "9", "module-info.class") => MergeStrategy.discard
  case PathList("module-info.class") =>
    MergeStrategy.discard // Discard any module-info.class globally
  case PathList("apache.commons.lang3", _ @_*) => MergeStrategy.discard
  case PathList("org.apache.hadoop", _ @_*) => MergeStrategy.first
  case PathList("com.amazonaws", _ @_*) => MergeStrategy.last
  case PathList("com.fasterxml.jackson") => MergeStrategy.first
  case PathList("META-INF", "io.netty.versions.properties") => MergeStrategy.first
  case PathList("org", "tensorflow", _ @_*) => MergeStrategy.first
  case PathList("META-INF", "mailcap.default") => MergeStrategy.first
  case PathList("META-INF", "mimetypes.default") => MergeStrategy.first
  case PathList("google", "protobuf", _*) => MergeStrategy.first
  case PathList("schemaorg_apache_xmlbeans", xs @ _*) => MergeStrategy.first
  case x =>
    val oldStrategy = (assembly / assemblyMergeStrategy).value
    oldStrategy(x)
}

/** Test tagging start */
// Command line fast:test
lazy val FastTest = config("fast") extend Test
// Command line slow:test
lazy val SlowTest = config("slow") extend Test

configs(FastTest, SlowTest)

(Test / parallelExecution) := false
(Test / logBuffered) := false
(Test / testOptions) := Seq(Tests.Argument("-l", "com.johnsnowlabs.tags.SlowTest")) // exclude

inConfig(FastTest)(Defaults.testTasks)
(FastTest / testOptions) := Seq(Tests.Argument("-l", "com.johnsnowlabs.tags.SlowTest")) // exclude
(FastTest / parallelExecution) := false

inConfig(SlowTest)(Defaults.testTasks)
(SlowTest / testOptions) := Seq(Tests.Argument("-n", "com.johnsnowlabs.tags.SlowTest")) // include
(SlowTest / parallelExecution) := false

/** Test tagging end */

// Explicit-suite opt-in only; ordinary Test/Fast/Slow filters remain unchanged.
// Example: taxonomyTest com.johnsnowlabs.nlp.embeddings.AlbertEmbeddingsTestSpec "onnx and embeddings and text"
// Optional trailing flags: --discover (no bodies), --allow-empty (intentional zero matches).
lazy val taxonomyTest = inputKey[Unit]("Run one ScalaTest suite using a quoted Boolean taxonomy expression")
taxonomyTest := Def.inputTaskDyn {
  val args = sbt.complete.DefaultParsers.spaceDelimited("suite expression [--discover] [--allow-empty]").parsed
  val quoted = args.map(arg => "\"" + arg.replace("\\", "\\\\").replace("\"", "\\\"") + "\"").mkString(" ")
  (Test / runMain).toTask(" com.johnsnowlabs.tags.TaxonomyRunner " + quoted)
}.evaluated

/** Enable for debugging */
(Test / testOptions) += Tests.Argument("-oF")

Test / javaOptions ++= Seq(
  "--add-exports=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED",
  "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
  "--add-opens=java.base/java.io=ALL-UNNAMED",
  "--add-opens=java.base/sun.security=ALL-UNNAMED", // gives warning: might not be needed
  "--add-opens=java.base/sun.security.action=ALL-UNNAMED" // gives warning: might not be needed
)
Test / fork := true // enable to apply javaOptions for tests

/** Disables tests in assembly */
(assembly / test) := {}

/** Publish test artifact * */
(Test / publishArtifact) := true

/** Copies the assembled jar to the pyspark/lib dir * */
lazy val copyAssembledJar = taskKey[Unit]("Copy assembled jar to python/lib")
lazy val copyAssembledJarForPyPi = taskKey[Unit]("Copy assembled jar to python/sparknlp/lib")

copyAssembledJar := {
  val jarFilePath = (assembly / assemblyOutputPath).value
  val newJarFilePath = baseDirectory(_ / "python" / "lib" / "sparknlp.jar").value
  IO.copyFile(jarFilePath, newJarFilePath)
  println(s"[info] $jarFilePath copied to $newJarFilePath ")
}

copyAssembledJarForPyPi := {
  val jarFilePath = (assembly / assemblyOutputPath).value
  val newJarFilePath = baseDirectory(_ / "python" / "sparknlp" / "lib" / "sparknlp.jar").value
  IO.copyFile(jarFilePath, newJarFilePath)
  println(s"[info] $jarFilePath copied to $newJarFilePath ")
}
