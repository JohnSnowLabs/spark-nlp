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
* `"stereo"`: assumes one speaker per input channel (two input columns, one per channel). Each
  channel goes through speech detection on its own and its turns are labelled after the
  channel (`SPEAKER_00` for the first column, `SPEAKER_01` for the second), with no clustering.
  A turn is flagged `overlap` when the other channel talks at the same time. Useful for
  call-center recordings with a dedicated channel per party.

`useProfile` applies a bundle of sensible defaults for a common recording shape: `"call_center"`
(2-party, stereo-first), `"meeting"` (several participants, mono), or `"podcast"` (few hosts,
mono).

For long-running sessions, cluster state can be carried across separate `transform()` calls with
`setPersistClusterState` (to snapshot state into each result's metadata) and
`setStreamingPriorState` (to resume from a previous snapshot), so the same voice keeps the same
speaker label across calls.

Each output annotation is one speaker turn: the label in `result` (`SPEAKER_00`, `SPEAKER_01`,
... in order of first appearance), and `begin`/`end` in milliseconds. Its `metadata` holds:

| Key | When | Value |
|---|---|---|
| `confidence` | always | how clearly the turn belongs to its speaker, `0.0000` to `1.0000` |
| `overlap` | always | `"true"` when someone else talks at the same time |
| `overlapClasses` | mono, overlapping turns | which local speaker slots the segmentation model saw overlapping |
| `channel` | always | input channel, `"0"` or `"1"` |
| `transcript` | `transcribe` is on | what was said in the turn |
| `transcriptionError` | a turn failed to transcribe | the error; the turn's transcript is left out |
| `clusterStateSnapshot` | `persistClusterState` is on | state to pass to `setStreamingPriorState` |

To score or share results in the standard RTTM format, `SpeakerDiarizer.toRTTM(turns, recordingId)`
(Python) and `RTTMExporter.toRTTM(turns, recordingId)` (Scala) write one recording's turns as RTTM
text.

Transcripts are in English unless `setAsrLanguage` names the spoken language (e.g. `<|fr|>`):
the bundled Whisper model's default prompt asks for English, so speech in another language
comes out translated, not transcribed. Set `setAsrTask("<|translate|>")` to translate into
English on purpose.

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
