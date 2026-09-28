{%- capture title -%}
SpeakerDiarizer
{%- endcapture -%}

{%- capture description -%}
Diarizes audio: labels who is speaking, when, and - optionally - what they said.

Bundles a speech/overlap segmentation model, a speaker-embedding model, and agglomerative
clustering to group turns by speaker. When a Whisper ASR sub-model has been bundled at load
time and `transcribe` is set to `true`, each turn's transcript is also produced.

The audio needs to be provided pre-processed as an array of floats.

Two channel modes are supported, set with `setChannelMode`:

* `"mono"` (default): runs the full ML pipeline (segmentation, embedding, clustering) over a
  single input column.
* `"stereo"`: assumes one speaker per input channel (two input columns, one per channel) and
  skips ML inference entirely - useful for call-center recordings with a dedicated channel per
  party.

`useProfile` applies a bundle of sensible defaults for a common recording shape: `"call_center"`
(2-party, stereo-first), `"meeting"` (several participants, mono), or `"podcast"` (few hosts,
mono).

For long-running sessions, cluster state can be carried across separate `transform()` calls with
`setPersistClusterState` (to snapshot state into each result's metadata) and
`setStreamingPriorState` (to resume from a previous snapshot), so the same voice keeps the same
speaker label across calls.

Transcription is off by default and entirely optional: without a bundled ASR sub-model, or with
`transcribe` left `false`, `SpeakerDiarizer` only detects who spoke when. Cropping the input
audio at each turn's `begin`/`end` and running the existing `WhisperForCTC` annotator over the
crops is an equally valid alternative that avoids bundling a second model into this annotator's
saved package.

Pretrained models can be loaded with `pretrained` of the companion object:

```scala
val diarizer = SpeakerDiarizer.pretrained()
  .setInputCols("audio_assembler")
  .setOutputCol("speakers")
```

The default model is `"speaker_diarizer_wespeaker"`, if no name is provided.

For available pretrained models please see the [Models Hub](https://sparknlp.org/models).

To see more extended examples, see
[SpeakerDiarizerTest](https://github.com/JohnSnowLabs/spark-nlp/blob/master/src/test/scala/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizerTest.scala).
{%- endcapture -%}

{%- capture input_anno -%}
AUDIO
{%- endcapture -%}

{%- capture output_anno -%}
SPEAKER
{%- endcapture -%}

{%- capture python_example -%}
import sparknlp
from sparknlp.base import *
from sparknlp.annotator import *
from pyspark.ml import Pipeline

audioAssembler = AudioAssembler() \
    .setInputCol("audio_content") \
    .setOutputCol("audio_assembler")

diarizer = SpeakerDiarizer.pretrained() \
    .setInputCols(["audio_assembler"]) \
    .setOutputCol("speakers")

pipeline = Pipeline().setStages([audioAssembler, diarizer])
processedAudioFloats = spark.createDataFrame([[rawFloats]]).toDF("audio_content")
result = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)
result.selectExpr("explode(speakers) as s") \
    .selectExpr("s.begin", "s.end", "s.result as speaker").show(truncate=False)
+-----+-----+----------+
|begin|end  |speaker   |
+-----+-----+----------+
|254  |6284 |SPEAKER_00|
|7232 |11200|SPEAKER_01|
|11707|15520|SPEAKER_01|
|16809|25694|SPEAKER_02|
|26929|33373|SPEAKER_00|
|34575|37622|SPEAKER_01|
|38908|45460|SPEAKER_02|
+-----+-----+----------+
{%- endcapture -%}

{%- capture scala_example -%}
import spark.implicits._
import com.johnsnowlabs.nlp.base._
import com.johnsnowlabs.nlp.annotators._
import com.johnsnowlabs.nlp.annotators.audio.SpeakerDiarizer
import org.apache.spark.ml.Pipeline

val audioAssembler: AudioAssembler = new AudioAssembler()
  .setInputCol("audio_content")
  .setOutputCol("audio_assembler")

val diarizer: SpeakerDiarizer = SpeakerDiarizer
  .pretrained()
  .setInputCols("audio_assembler")
  .setOutputCol("speakers")

val pipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, diarizer))

val processedAudioFloats = Seq(rawFloats).toDF("audio_content")

val result = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)
result.selectExpr("explode(speakers) as s")
  .selectExpr("s.begin", "s.end", "s.result as speaker").show(truncate = false)
+-----+-----+----------+
|begin|end  |speaker   |
+-----+-----+----------+
|254  |6284 |SPEAKER_00|
|7232 |11200|SPEAKER_01|
|11707|15520|SPEAKER_01|
|16809|25694|SPEAKER_02|
|26929|33373|SPEAKER_00|
|34575|37622|SPEAKER_01|
|38908|45460|SPEAKER_02|
+-----+-----+----------+
{%- endcapture -%}

{%- capture api_link -%}
[SpeakerDiarizer](/api/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizer)
{%- endcapture -%}

{%- capture python_api_link -%}
[SpeakerDiarizer](/api/python/reference/autosummary/sparknlp/annotator/audio/speaker_diarizer/index.html?highlight=speakerdiarizer#python.sparknlp.annotator.audio.speaker_diarizer.SpeakerDiarizer)
{%- endcapture -%}

{%- capture source_link -%}
[SpeakerDiarizer](https://github.com/JohnSnowLabs/spark-nlp/tree/master/src/main/scala/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizer.scala)
{%- endcapture -%}

{% include templates/anno_template.md
title=title
description=description
input_anno=input_anno
output_anno=output_anno
python_example=python_example
scala_example=scala_example
api_link=api_link
python_api_link=python_api_link
source_link=source_link
%}
