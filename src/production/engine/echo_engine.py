
##################################################################################################
# Project Echo - Production Echo Engine
#
# Canonical runtime for standard Simulator/MQTT and IoT processing.
# Includes EfficientNetV2 TFLite inference while preserving legacy Engine functionality.
#
# Original Engine: Project Echo
# IoT integration: IoT Team and Engine Team
# EfficientNetV2 TFLite integration: Engine Team
##################################################################################################


##################################################################################################
# library imports
##################################################################################################

# disable warnings
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ENGINE_DIR = Path(__file__).resolve().parent
YAMNET_DIR = ENGINE_DIR / "yamnet_dir"

# os environment
import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import time
import requests
import base64
import io
import json
import tempfile
import pickle
import math
import numpy as np
import pandas as pd
import soundfile as sf
import sys
sys.path.append("yamnet/")


from platform import python_version
from pathlib import Path

import diskcache as dc
# image processing related libraries
import librosa
# generic libraries
import paho.mqtt.client as paho
# tensor flow / keras related libraries
import tensorflow as tf
from tensorflow.keras.models import load_model

from google.cloud import storage

# yamnet related imports
from yamnet_dir import params as params
from yamnet_dir import yamnet as yamnet_module

# lat long approximation
import random
from geopy.distance import geodesic

# database libraries
import pymongo
from helpers import melspectrogram_to_cam

# for weather label
from sklearn.preprocessing import LabelEncoder

# Sprint 2 inference wrapper
from inference_wrapper import (
    InferenceResponse,
    InferenceWrapper,
    InferenceValidator,
    BackendAdapter,
)

# print system information
print('Python Version           : ', python_version())
print('TensorFlow Version       : ', tf.__version__)
print('Librosa Version          : ', librosa.__version__)


def load_keras_model_file(model_path):
    """
    Load a Keras model and provide clear errors for invalid paths
    or corrupt model files.
    """

    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("Model path must be a non-empty string")

    try:
        return load_model(model_path)

    except OSError as error:
        raise FileNotFoundError(
            f"Model file could not be loaded: {model_path}"
        ) from error

    except ValueError as error:
        raise ValueError(
            f"Invalid or corrupt model file: {model_path}"
        ) from error


# Load the necessary data and models
YAMNET_DIR = Path(__file__).resolve().parent / "yamnet_dir"
with open(YAMNET_DIR / "class_names.pkl", "rb") as f:

    class_names = pickle.load(f)

with open(YAMNET_DIR / "label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

yamnet = yamnet_module.yamnet_frames_model(params)
yamnet.load_weights(str(YAMNET_DIR / "yamnet.h5"))
yamnet_classes = yamnet_module.class_names(str(YAMNET_DIR / "yamnet_class_map.csv"))
model = load_model(str(YAMNET_DIR / "model_3_82_16000.h5"))

# Load the YAMNet SavedModel for feature extraction
yamnet_model = tf.saved_model.load(str(YAMNET_DIR / "model"))

class EchoEngine():

    ##################################################################################################
    ##################################################################################################
    def __init__(self) -> None:

        # Load the engine config JSON file into a dictionary
        try:
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'echo_engine.json')
            with open(file_path, 'r') as f:
                self.config = json.load(f)
            self.config['AUDIO_WINDOW'] = None
            print(f"Echo Engine configuration successfully loaded", flush=True)
        except:
            print(f"Could not engine config : {file_path}")

        # Load the project echo credentials into a dictionary
        try:
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'echo_credentials.json')
            with open(file_path, 'r') as f:
                self.credentials = json.load(f)
            print(f"Echo Engine credentials successfully loaded", flush=True)
        except:
            print(f"Could not engine credentials : {file_path}")

        # Setup database client and connect
        try:
            self.connection_string = (
                f"mongodb://{self.credentials['DB_USERNAME']}:"
                f"{self.credentials['DB_PASSWORD']}@"
                f"{self.config['DB_HOSTNAME']}/EchoNet"
            )

            myclient = pymongo.MongoClient(self.connection_string)
            self.echo_store = myclient["EchoNet"]

            print(
                f"Found echo store database names: "
                f"{myclient.list_database_names()}",
                flush=True
            )

        except Exception as e:
            print(
                f"Failed to establish database connection: {e}",
                flush=True
            )

        # Load the selected EfficientNetV2 TFLite model
        self.eff_interpreter = None
        self.eff_input_details = None
        self.eff_output_details = None
        self.eff_class_mapping = None
        self.eff_preprocess_config = None

        if getattr(self, "config", {}).get("ACTIVE_INFERENCE_MODEL") == "efficientnetv2_tflite":
            try:
                engine_directory = Path(__file__).resolve().parent

                model_path = (
                    engine_directory
                    / self.config["EFFICIENTNETV2_MODEL_PATH"]
                ).resolve()

                class_mapping_path = (
                    engine_directory
                    / self.config["EFFICIENTNETV2_CLASS_MAPPING_PATH"]
                ).resolve()

                preprocess_config_path = (
                    engine_directory
                    / self.config["EFFICIENTNETV2_PREPROCESS_CONFIG_PATH"]
                ).resolve()

                required_files = {
                    "TFLite model": model_path,
                    "class mapping": class_mapping_path,
                    "preprocessing configuration": preprocess_config_path
                }

                for file_description, required_path in required_files.items():
                    if not required_path.is_file():
                        raise FileNotFoundError(
                            f"{file_description} was not found: {required_path}"
                        )

                self.eff_interpreter = tf.lite.Interpreter(
                    model_path=str(model_path)
                )
                self.eff_interpreter.allocate_tensors()

                self.eff_input_details = (
                    self.eff_interpreter.get_input_details()
                )
                self.eff_output_details = (
                    self.eff_interpreter.get_output_details()
                )

                with class_mapping_path.open(
                    "r",
                    encoding="utf-8"
                ) as mapping_file:
                    self.eff_class_mapping = json.load(mapping_file)

                with preprocess_config_path.open(
                    "r",
                    encoding="utf-8"
                ) as config_file:
                    self.eff_preprocess_config = json.load(config_file)

                input_shape = tuple(
                    int(value)
                    for value in self.eff_input_details[0]["shape"]
                )
                output_shape = tuple(
                    int(value)
                    for value in self.eff_output_details[0]["shape"]
                )

                input_dtype = self.eff_input_details[0]["dtype"]
                output_dtype = self.eff_output_details[0]["dtype"]

                index_to_label = self.eff_class_mapping.get(
                    "index_to_label",
                    {}
                )

                if not index_to_label:
                    raise ValueError(
                        "class_mapping.json does not contain "
                        "a valid index_to_label mapping."
                    )

                expected_class_count = output_shape[-1]

                if len(index_to_label) != expected_class_count:
                    raise ValueError(
                        "Class mapping and model output count do not match. "
                        f"Model outputs {expected_class_count} classes, "
                        f"but the mapping contains {len(index_to_label)}."
                    )

                print(
                    "EfficientNetV2 TFLite model loaded successfully.",
                    flush=True
                )
                print(f"Model path: {model_path}", flush=True)
                print(
                    f"Input shape: {input_shape}",
                    flush=True
                )
                print(
                    f"Input dtype: {input_dtype}",
                    flush=True
                )
                print(
                    f"Output shape: {output_shape}",
                    flush=True
                )
                print(
                    f"Output dtype: {output_dtype}",
                    flush=True
                )
                print(
                    f"Species classes: {len(index_to_label)}",
                    flush=True
                )

            except Exception as e:
                raise RuntimeError(
                    "Failed to initialise the selected EfficientNetV2 "
                    f"TFLite model: {e}"
                ) from e

        else:
            print(
                "EfficientNetV2 TFLite is not the active inference model.",
                flush=True
            )


    ##################################################################################################
    # This function uses the google bucket with audio files and
    # leverages the folder names as the official species names
    # Note: to run this you will need to first authenticate
    # See https://github.com/DataBytes-Organisation/Project-Echo/tree/main/src/Prototypes/data#readme
    ##################################################################################################
    def gcp_load_species_list(self):

        species_names = set()

        bucket_name = self.config['BUCKET_NAME']
        os.environ["GCLOUD_PROJECT"] = self.config['GCLOUD_PROJECT']

        storage_client = storage.Client()
        bucket = storage_client.get_bucket(bucket_name)
        blobs = bucket.list_blobs()  # Get list of files
        for blob in blobs:
            folder_name = blob.name.split('/')[0]
            species_names.add(folder_name)

        result = list(species_names)
        result.sort()

        return result

    # Load species names from class_mapping.json, or from GCP for the old model
    def load_species_list(self):
        if self.eff_class_mapping is not None:
            index_to_label = self.eff_class_mapping["index_to_label"]
            return [index_to_label[str(i)] for i in range(len(index_to_label))]
        return self.gcp_load_species_list()


    ########################################################################################
    # Function to predict class and probability given a prediction
    ########################################################################################
    def predict_class(self, predictions):
        # Get the index of the class with the highest predicted probability
        predicted_index = int(tf.argmax(tf.squeeze(predictions)).numpy())

        if predicted_index < 0 or predicted_index >= len(self.class_names):
            raise IndexError(
                f"Predicted class index {predicted_index} is out of range "
                f"for {len(self.class_names)} classes."
            )

        predicted_class = self.class_names[predicted_index]
        # Calculate the predicted probability for the selected class
        predicted_probability = 100.0 * tf.nn.softmax(predictions)[predicted_index].numpy()
        # Round the probability to 2 decimal places
        predicted_probability = tf.nn.softmax(predictions)[predicted_index].numpy()
        return predicted_class, predicted_probability


    ########################################################################################
    # this method takes in string and ecodes to audio binary data
    ########################################################################################
    def string_to_audio(self, audio_string) -> bytes:
        base64_img_bytes = audio_string.encode('utf-8')
        decoded_data = base64.decodebytes(base64_img_bytes)
        return decoded_data

    ########################################################################################
    # this method takes in string and ecodes to audio binary data
    ########################################################################################
    def recorded_string_to_audio(self, audio_string) -> bytes:
        decoded_data = base64.b64decode(audio_string)
        return decoded_data

    ########################################################################################
    # this function is adapted from generic_engine_pipeline.ipynb
    # TODO: need to create a pipeline library and link same code into engine
    ########################################################################################
    def load_random_subsection(self, tmp_audio_t, duration_secs):

        # Determine the audio file's duration in seconds
        audio_duration_secs = tf.shape(tmp_audio_t)[0] / self.config['AUDIO_SAMPLE_RATE']

        if audio_duration_secs>duration_secs:

            # Calculate the starting point of the 5-second subsection
            max_start = tf.cast(audio_duration_secs - duration_secs, tf.float32)
            start_time_secs = tf.random.uniform((), 0.0, max_start, dtype=tf.float32)

            start_index = tf.cast(start_time_secs * self.config['AUDIO_SAMPLE_RATE'], dtype=tf.int32)

            # Load the 5-second subsection
            end_index = tf.cast(start_index + tf.cast(duration_secs, tf.int32) * self.config['AUDIO_SAMPLE_RATE'], tf.int32)

            subsection = tmp_audio_t[start_index : end_index]

        else:
            # Pad the subsection with silence if it's shorter than 5 seconds
            padding_length = duration_secs * self.config['AUDIO_SAMPLE_RATE'] - tf.shape(tmp_audio_t)[0]
            padding = tf.zeros([padding_length], dtype=tmp_audio_t.dtype)
            subsection = tf.concat([tmp_audio_t, padding], axis=0).numpy()

        return subsection

    def load_specific_subsection(self, tmp_audio_t, start_time_secs, end_time_secs, sample_rate):
        # Ensure start and end times are within the audio duration
        audio_duration_secs = tf.shape(tmp_audio_t)[0] / sample_rate
        if end_time_secs > audio_duration_secs:
            end_time_secs = audio_duration_secs

        # Convert start and end times to sample indices
        start_index = tf.cast(start_time_secs * sample_rate, dtype=tf.int32)
        end_index = tf.cast(end_time_secs * sample_rate, dtype=tf.int32)

        # Load the specified subsection
        subsection = tmp_audio_t[start_index:end_index]

        # If the subsection is shorter than expected, pad it with silence
        expected_length = int((end_time_secs - start_time_secs) * sample_rate)
        if subsection.shape[0] < expected_length:
            padding_length = expected_length - subsection.shape[0]
            padding = tf.zeros([padding_length], dtype=tmp_audio_t.dtype)
            subsection = tf.concat([subsection, padding], axis=0)

        return subsection

    ########################################################################################
    # this function is adapted from generic_engine_pipeline.ipynb
    # TODO: need to create a pipeline library and link same code into engine
    ########################################################################################
    def combined_pipeline(self, audio_clip, mode):

        sample_rate = 0

        if(str(mode) == "Recording_Mode"):
            print("recording mode 1")
            # Create a file-like object from the bytes.
            file = io.BytesIO(audio_clip)

            # Load the audio data with librosa
            audio_clip, sample_rate = librosa.load(file, sr=self.config['AUDIO_SAMPLE_RATE'])

        elif(str(mode) == "Recording_Mode_V2"):
            print("recording mode 2")
            # Create a file-like object from the bytes.
            file = io.BytesIO(audio_clip)

            # Load the audio data with librosa
            audio_clip, sample_rate = librosa.load(file, sr=self.config['AUDIO_SAMPLE_RATE'])

        else:
            print("animal mode")
            # Create a file-like object from the bytes.
            file = io.BytesIO(audio_clip)

            # Load the audio data with librosa
            audio_clip, sample_rate = librosa.load(file, sr=self.config['AUDIO_SAMPLE_RATE'])

        # keep right channel only
        if audio_clip.ndim == 2 and audio_clip.shape[0] == 2:
            audio_clip = audio_clip[1, :]

        # cast to float32 type
        audio_clip = audio_clip.astype(np.float32)

        # analyse a random 5 second subsection
        audio_clip = self.load_random_subsection(audio_clip, duration_secs=self.config['AUDIO_CLIP_DURATION'])

        # Compute the mel-spectrogram
        image = librosa.feature.melspectrogram(
            y=audio_clip,
            sr=self.config['AUDIO_SAMPLE_RATE'],
            n_fft=self.config['AUDIO_NFFT'],
            hop_length=self.config['AUDIO_STRIDE'],
            n_mels=self.config['AUDIO_MELS'],
            fmin=self.config['AUDIO_FMIN'],
            fmax=self.config['AUDIO_FMAX'],
            win_length=self.config['AUDIO_WINDOW'])

        # Optionally convert the mel-spectrogram to decibel scale
        image = librosa.power_to_db(
            image,
            top_db=self.config['AUDIO_TOP_DB'],
            ref=1.0)

        # Calculate the expected number of samples in a clip
        expected_clip_samples = int(self.config['AUDIO_CLIP_DURATION'] * self.config['AUDIO_SAMPLE_RATE'] / self.config['AUDIO_STRIDE'])

        # swap axis and clip to expected samples to avoid rounding errors
        image = np.moveaxis(image, 1, 0)
        image = image[0:expected_clip_samples,:]

        # reshape into standard 3 channels to add the color channel
        image = tf.expand_dims(image, -1)

        # most pre-trained model classifer model expects 3 color channels
        image = tf.repeat(image, self.config['MODEL_INPUT_IMAGE_CHANNELS'], axis=2)

        # calculate the image shape and ensure it is correct
        expected_clip_samples = int(self.config['AUDIO_CLIP_DURATION'] * self.config['AUDIO_SAMPLE_RATE'] / self.config['AUDIO_STRIDE'])
        image = tf.ensure_shape(image, [expected_clip_samples, self.config['AUDIO_MELS'], self.config['MODEL_INPUT_IMAGE_CHANNELS']])

        # note here a high quality LANCZOS5 is applied to resize the image to match model image input size
        image = tf.image.resize(image, (self.config['MODEL_INPUT_IMAGE_WIDTH'],self.config['MODEL_INPUT_IMAGE_HEIGHT']),
                                method=tf.image.ResizeMethod.LANCZOS5)

        # rescale to range [0,1]
        image = image - tf.reduce_min(image)
        image = image / (tf.reduce_max(image)+0.0000001)

        return image, audio_clip, sample_rate

    def efficientnetv2_preprocess_audio_bytes(self, audio_clip):
        """
        Convert raw audio bytes into the tensor required by the selected
        EfficientNetV2 TFLite model.

        Expected input shape:
        [1, 1, 128, 313]
        """

        if self.eff_interpreter is None:
            raise RuntimeError(
                "EfficientNetV2 TFLite interpreter is not initialised."
            )

        if not self.eff_preprocess_config:
            raise RuntimeError(
                "EfficientNetV2 preprocessing configuration is not loaded."
            )

        audio_file = io.BytesIO(audio_clip)

        target_sr = int(
            self.eff_preprocess_config["target_sr"]
        )
        duration_s = float(
            self.eff_preprocess_config["duration_s"]
        )
        n_mels = int(
            self.eff_preprocess_config["n_mels"]
        )
        hop_length = int(
            self.eff_preprocess_config["hop_length"]
        )
        fmin = float(
            self.eff_preprocess_config["fmin"]
        )
        fmax = float(
            self.eff_preprocess_config["fmax"]
        )

        # Decode audio, convert to mono and resample.
        audio, sample_rate = librosa.load(
            audio_file,
            sr=target_sr,
            mono=True
        )

        audio = audio.astype(np.float32)

        target_length = int(target_sr * duration_s)

        # Deterministic fixed-length processing.
        if len(audio) < target_length:
            audio = np.pad(
                audio,
                (0, target_length - len(audio)),
                mode="constant"
            )
        else:
            audio = audio[:target_length]

        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio,
            sr=target_sr,
            n_mels=n_mels,
            hop_length=hop_length,
            fmin=fmin,
            fmax=fmax
        )

        mel_db = librosa.power_to_db(
            mel_spectrogram,
            ref=np.max
        ).astype(np.float32)

        # Same per-sample standardisation used during validation.
        mel_mean = float(np.mean(mel_db))
        mel_std = float(np.std(mel_db))

        mel_db = (
            mel_db - mel_mean
        ) / (
            mel_std + 1e-6
        )

        # NCHW shape: [batch, channel, mel, time]
        input_tensor = np.expand_dims(
            mel_db,
            axis=0
        )
        input_tensor = np.expand_dims(
            input_tensor,
            axis=0
        )

        expected_shape = tuple(
            int(value)
            for value in self.eff_input_details[0]["shape"]
        )

        if tuple(input_tensor.shape) == expected_shape:
            final_tensor = input_tensor

        else:
            # Support a future NHWC TFLite export if required.
            nhwc_tensor = np.transpose(
                input_tensor,
                (0, 2, 3, 1)
            )

            if tuple(nhwc_tensor.shape) == expected_shape:
                final_tensor = nhwc_tensor
            else:
                raise ValueError(
                    "EfficientNetV2 input tensor shape mismatch. "
                    f"Expected {expected_shape}, "
                    f"generated NCHW {input_tensor.shape}, "
                    f"generated NHWC {nhwc_tensor.shape}."
                )

        expected_dtype = self.eff_input_details[0]["dtype"]

        final_tensor = final_tensor.astype(
            expected_dtype,
            copy=False
        )

        return final_tensor, audio, sample_rate


    def efficientnetv2_tflite_predict_from_audio_bytes(
        self,
        audio_clip
    ):
        """
        Run local EfficientNetV2 TFLite inference using raw audio bytes.
        """

        if self.eff_interpreter is None:
            raise RuntimeError(
                "EfficientNetV2 TFLite interpreter is not initialised."
            )

        input_tensor, processed_audio, sample_rate = (
            self.efficientnetv2_preprocess_audio_bytes(
                audio_clip
            )
        )

        input_details = self.eff_input_details[0]
        output_details = self.eff_output_details[0]

        self.eff_interpreter.set_tensor(
            input_details["index"],
            input_tensor
        )

        self.eff_interpreter.invoke()

        model_output = self.eff_interpreter.get_tensor(
            output_details["index"]
        )

        if model_output.ndim != 2 or model_output.shape[0] != 1:
            raise ValueError(
                "Unexpected EfficientNetV2 output shape: "
                f"{model_output.shape}"
            )

        logits = model_output[0].astype(
            np.float32
        )

        # Numerically stable softmax.
        shifted_logits = logits - np.max(logits)
        exp_values = np.exp(shifted_logits)
        probabilities = exp_values / np.sum(exp_values)

        predicted_index = int(
            np.argmax(probabilities)
        )

        confidence = float(
            probabilities[predicted_index]
        )

        index_to_label = self.eff_class_mapping[
            "index_to_label"
        ]

        predicted_class = index_to_label.get(
            str(predicted_index)
        )

        if predicted_class is None:
            raise KeyError(
                "No species label exists for model output index "
                f"{predicted_index}."
            )

        predicted_probability = round(
            confidence * 100.0,
            2
        )

        top_indices = np.argsort(
            probabilities
        )[::-1][:5]

        top_predictions = []

        for index in top_indices:
            class_index = int(index)

            label = index_to_label.get(
                str(class_index),
                f"Class_Index_{class_index}"
            )

            top_predictions.append(
                {
                    "index": class_index,
                    "label": label,
                    "confidence": float(
                        probabilities[class_index]
                    )
                }
            )

        print(
            f"EfficientNetV2 input tensor shape: "
            f"{input_tensor.shape}",
            flush=True
        )
        print(
            f"EfficientNetV2 output tensor shape: "
            f"{model_output.shape}",
            flush=True
        )

        return (
            predicted_class,
            predicted_probability,
            processed_audio,
            sample_rate,
            top_predictions
        )


    # this method takes in binary audio data and encodes to string
    def audio_to_string(self, audio_binary) -> str:
        base64_encoded_data = base64.b64encode(audio_binary)
        base64_message = base64_encoded_data.decode('utf-8')
        return base64_message


    def _normalise_lla_field(self, value, field_name, allow_null=False):
        """
        Convert one LLA field to the standard object shape.

        Accepts a 3-element [lat, lon, alt] array, an already-valid
        {latitude, longitude, altitude} object, or null when allowed.
        """

        if value is None:
            if allow_null:
                return None
            raise ValueError(
                f"Malformed LLA for {field_name}: "
                "field is required and cannot be null."
            )

        if isinstance(value, dict):
            required_keys = ("latitude", "longitude", "altitude")
            missing_keys = [
                key for key in required_keys if key not in value
            ]
            if missing_keys:
                raise ValueError(
                    f"Malformed LLA for {field_name}: "
                    "expected keys latitude, longitude, altitude. "
                    f"Missing: {missing_keys}."
                )
            try:
                return {
                    "latitude": float(value["latitude"]),
                    "longitude": float(value["longitude"]),
                    "altitude": float(value["altitude"]),
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Malformed LLA for {field_name}: "
                    "latitude, longitude and altitude must be numeric."
                ) from error

        if isinstance(value, (list, tuple)):
            if len(value) != 3:
                raise ValueError(
                    f"Malformed LLA for {field_name}: "
                    "expected a 3-element array "
                    "[latitude, longitude, altitude], "
                    f"got length {len(value)}."
                )
            try:
                return {
                    "latitude": float(value[0]),
                    "longitude": float(value[1]),
                    "altitude": float(value[2]),
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Malformed LLA for {field_name}: "
                    "array values must be numeric "
                    "[latitude, longitude, altitude]."
                ) from error

        raise ValueError(
            f"Malformed LLA for {field_name}: "
            "expected an object with latitude, longitude and altitude, "
            "a 3-element array, or null."
        )


    def _is_legacy_simulator_payload(self, audio_event):
        """
        Identify the current Simulator / HMI MQTT shape so sourceType
        can be defaulted only for those messages.
        """

        if audio_event.get("audioFile") is not None:
            return True
        if audio_event.get("mode") is not None:
            return True

        for field_name in (
            "microphoneLLA",
            "animalEstLLA",
            "animalTrueLLA",
        ):
            if isinstance(audio_event.get(field_name), (list, tuple)):
                return True

        return False


    def normalise_mqtt_audio_event(self, audio_event):
        """
        Normalise an MQTT audio event at the Engine input boundary.

        Standard-schema messages are accepted unchanged (aside from
        numeric LLA coercion). Legacy Simulator 3-element LLA arrays
        are converted to objects. sourceType is preserved when present
        and defaulted to "simulator" only for legacy Simulator messages.
        """

        if not isinstance(audio_event, dict):
            raise ValueError(
                "Malformed MQTT payload: expected a JSON object."
            )

        # Preserve extra legacy fields such as mode and audioFile.
        normalised = dict(audio_event)

        source_type = normalised.get("sourceType")
        if source_type in (None, ""):
            if self._is_legacy_simulator_payload(audio_event):
                normalised["sourceType"] = "simulator"
            else:
                raise ValueError(
                    "Malformed MQTT payload: sourceType is required "
                    "for standard messages and must be 'real' or "
                    "'simulator'."
                )
        elif source_type not in ("real", "simulator"):
            raise ValueError(
                "Malformed MQTT payload: sourceType must be "
                f"'real' or 'simulator', got {source_type!r}."
            )

        normalised["microphoneLLA"] = self._normalise_lla_field(
            normalised.get("microphoneLLA"),
            "microphoneLLA",
            allow_null=False,
        )
        normalised["animalEstLLA"] = self._normalise_lla_field(
            normalised.get("animalEstLLA"),
            "animalEstLLA",
            allow_null=True,
        )
        normalised["animalTrueLLA"] = self._normalise_lla_field(
            normalised.get("animalTrueLLA"),
            "animalTrueLLA",
            allow_null=True,
        )

        return normalised


    ########################################################################################
    ########################################################################################
    def on_subscribe(self, client, userdata, mid, granted_qos):
        print(f"Subscribed: message id {mid} with qos {granted_qos}")


    ########################################################################################
    ########################################################################################
    def on_message(self, client, userdata, msg):
        print("Recieved audio message, processing via engine model...")
        try:
            audio_event = json.loads(msg.payload)
            audio_event = self.normalise_mqtt_audio_event(audio_event)
            print(audio_event['timestamp'])

            audio_clip = ""
            image = None
            sample_rate = 0

            # audioFile is legacy Simulator/HMI routing only.
            # Standard ESP32/Simulator messages omit it and use EfficientNetV2.
            audio_file = audio_event.get("audioFile")

            if(audio_file == "Recording_Mode"): # classic model

                print("Recording_Mode - EfficientNetV2 TFLite")

                audio_clip = self.string_to_audio(
                    audio_event["audioClip"]
                )

                (
                    predicted_class,
                    predicted_probability,
                    processed_audio,
                    sample_rate,
                    top_predictions
                ) = self.efficientnetv2_tflite_predict_from_audio_bytes(
                    audio_clip
                )

                print(
                    f"Predicted class : {predicted_class}",
                    flush=True
                )
                print(
                    f"Predicted probability : {predicted_probability}",
                    flush=True
                )
                print(
                    f"Top predictions : {top_predictions}",
                    flush=True
                )

                self.echo_api_send_detection_event(
                    audio_event,
                    sample_rate,
                    predicted_class,
                    predicted_probability
                )

            elif(audio_file == "Recording_Mode_V2"):
                # convert to string representation of audio to binary for processing
                print("Recording_Mode_V2")
                sample_rate = 16000
                audio_clip = self.string_to_audio(audio_event['audioClip'])
                file = io.BytesIO(audio_clip)
                #wav = 'yamnet_dir/cat-goat-dingo.wav'
                data_frame, audio_clip = self.sound_event_detection(file, sample_rate)
                iteration_count = 0

                for index, row in data_frame.iterrows():
                    #start_time	end_time	echonet_label_1	echonet_confidence_1
                    start_time = float(row['start_time'])
                    end_time = float(row['end_time'])
                    predicted_class = row['echonet_label_1']

                    if predicted_class == "Sus_Scrofa":
                        predicted_class = "Sus Scrofa"

                    predicted_probability = round(float(row['echonet_confidence_1']) * 100.0, 2)

                    print(f'Predicted class : {predicted_class}')
                    print(f'Predicted probability : {predicted_probability}')

                    audio_subsection = self.load_specific_subsection(audio_clip, start_time, end_time, sample_rate)

                    # update the audio event with the re-sampled audio
                    audio_event["audioClip"] = self.audio_to_string(audio_subsection)

                    # LLA fields are objects after MQTT input normalisation.
                    estimated_lla = audio_event['animalEstLLA'] or {}
                    new_lat = estimated_lla.get("latitude")
                    new_lon = estimated_lla.get("longitude")

                    if(iteration_count > 0):
                        lat = estimated_lla.get("latitude")
                        lon = estimated_lla.get("longitude")

                        new_lat, new_lon = self.generate_random_location(lat, lon, 50, 100)

                    new_lla = {
                        "latitude": new_lat,
                        "longitude": new_lon,
                        "altitude": 0.0,
                    }

                    audio_event['animalEstLLA'] = new_lla
                    audio_event['animalTrueLLA'] = new_lla

                    # populate the database with the result
                    self.echo_api_send_detection_event(
                        audio_event,
                        sample_rate,
                        predicted_class,
                        predicted_probability)

                    iteration_count = iteration_count + 1

            else:  # simulate animals mode
                print(
                    "Animal_Mode - EfficientNetV2 TFLite",
                    flush=True
                )

                # Decode the original base64 audio payload.
                audio_clip = self.string_to_audio(
                    audio_event["audioClip"]
                )

                (
                    predicted_class,
                    predicted_probability,
                    processed_audio,
                    sample_rate,
                    top_predictions
                ) = self.efficientnetv2_tflite_predict_from_audio_bytes(
                    audio_clip
                )

                print(
                    f"Predicted class : {predicted_class}",
                    flush=True
                )
                print(
                    f"Predicted probability : {predicted_probability}",
                    flush=True
                )
                print(
                    f"Top predictions : {top_predictions}",
                    flush=True
                )

                # Keep the original valid base64 audioClip in audio_event.
                self.echo_api_send_detection_event(
                    audio_event,
                    sample_rate,
                    predicted_class,
                    predicted_probability
                )

        except Exception as e:
            # Catch the exception and print it to the console
            print(f"An error occurred: {e}", flush=True)


    ########################################################################################
    # this function populates the database with the prediction results
    ########################################################################################
    def echo_api_send_detection_event(
        self, audio_event, sample_rate, predicted_class, predicted_probability
    ):
        # ---------------------------------------------------------
        # Step 1: Validate required input fields
        # ---------------------------------------------------------
        valid, error = InferenceValidator.validate_required_fields(audio_event)

        if not valid:
            InferenceWrapper.build_failure(
                timestamp=audio_event.get("timestamp", ""),
                sensorId=audio_event.get("sensorId", ""),
                sampleRate=sample_rate,
                error_code=error["code"],
                error_message=error["message"]
            )
            return

        # ---------------------------------------------------------
        # Step 2: Validate audio
        # ---------------------------------------------------------
        valid, error = InferenceValidator.validate_audio(
            audio_event.get("audioClip")
        )

        if not valid:
            InferenceWrapper.build_failure(
                timestamp=audio_event.get("timestamp", ""),
                sensorId=audio_event.get("sensorId", ""),
                sampleRate=sample_rate,
                error_code=error["code"],
                error_message=error["message"]
            )
            return

        # ---------------------------------------------------------
        # Step 3: Validate sample rate
        # ---------------------------------------------------------
        valid, error = InferenceValidator.validate_sample_rate(sample_rate)

        if not valid:
            InferenceWrapper.build_failure(
                timestamp=audio_event.get("timestamp", ""),
                sensorId=audio_event.get("sensorId", ""),
                sampleRate=sample_rate,
                error_code=error["code"],
                error_message=error["message"]
            )
            return

        # ---------------------------------------------------------
        # Step 4: Validate prediction
        # ---------------------------------------------------------
        valid, error = InferenceValidator.validate_prediction(
            predicted_class,
            predicted_probability
        )

        if not valid:
            InferenceWrapper.build_failure(
                timestamp=audio_event.get("timestamp", ""),
                sensorId=audio_event.get("sensorId", ""),
                sampleRate=sample_rate,
                error_code=error["code"],
                error_message=error["message"]
            )
            return

        # ---------------------------------------------------------
        # Step 5: Preserve the MQTT sample rate when provided
        # ---------------------------------------------------------
        if (
            "sampleRate" in audio_event
            and audio_event["sampleRate"] is not None
        ):
            output_sample_rate = audio_event["sampleRate"]
        else:
            output_sample_rate = sample_rate

        # ---------------------------------------------------------
        # Step 6: Convert GPS data into standard GPS objects
        # ---------------------------------------------------------
        microphone_lla = audio_event.get("microphoneLLA")

        if isinstance(microphone_lla, dict):
            microphone_lla_object = microphone_lla
        else:
            microphone_lla_object = {
                "latitude": microphone_lla[0],
                "longitude": microphone_lla[1],
                "altitude": microphone_lla[2]
            }

        animal_est_lla = audio_event.get("animalEstLLA")
        animal_est_lla_object = None

        if animal_est_lla:
            if isinstance(animal_est_lla, dict):
                animal_est_lla_object = animal_est_lla
            else:
                animal_est_lla_object = {
                    "latitude": animal_est_lla[0],
                    "longitude": animal_est_lla[1],
                    "altitude": animal_est_lla[2]
                }

        animal_true_lla = audio_event.get("animalTrueLLA")
        animal_true_lla_object = None

        if animal_true_lla:
            if isinstance(animal_true_lla, dict):
                animal_true_lla_object = animal_true_lla
            else:
                animal_true_lla_object = {
                    "latitude": animal_true_lla[0],
                    "longitude": animal_true_lla[1],
                    "altitude": animal_true_lla[2]
                }

        # ---------------------------------------------------------
        # Step 7: Build standard inference response
        # ---------------------------------------------------------
        response = InferenceWrapper.build_success(
            timestamp=audio_event["timestamp"],
            species=predicted_class,
            confidence=predicted_probability,
            sensorId=audio_event["sensorId"],
            microphoneLLA=microphone_lla_object,
            animalEstLLA=animal_est_lla_object,
            animalTrueLLA=animal_true_lla_object,
            animalLLAUncertainty=audio_event.get(
                "animalLLAUncertainty"
            ),
            audioClip=audio_event["audioClip"],
            sampleRate=output_sample_rate
        )

        # ---------------------------------------------------------
        # Step 8: Convert standard response to Backend format
        # ---------------------------------------------------------
        backend_payload = BackendAdapter.to_backend_payload(response)

        # Preserve the current Backend sourceType field.
        if "sourceType" in audio_event:
            backend_payload["sourceType"] = audio_event["sourceType"]

        # ---------------------------------------------------------
        # Step 9: Send Backend payload with configured retry handling
        # ---------------------------------------------------------
        config = getattr(self, "config", {})

        # Report which inference model produced the detection. Kept on the
        # Backend payload rather than the wrapper response so the standard
        # inference schema stays transport-agnostic.
        backend_payload["source_model"] = (
            config.get("ACTIVE_INFERENCE_MODEL") or "unknown"
        )

        url = config.get(
         "API_URL",
         "http://ts-api-cont:9000/engine/event"
        )
        timeout_seconds = config.get("API_TIMEOUT_SECONDS", 5)
        retry_count = config.get("API_RETRY_COUNT", 2)
        max_attempts = retry_count + 1

        headers = {}
        engine_api_key = os.getenv("ENGINE_API_KEY")
        if engine_api_key:
            headers["X-Engine-Api-Key"] = engine_api_key

        last_error_message = None

        for attempt in range(1, max_attempts + 1):
            try:
                backend_response = requests.post(
                    url,
                    json=backend_payload,
                    timeout=timeout_seconds,
                    headers=headers or None,
                )

            except requests.exceptions.Timeout as error:
                last_error_message = (
                    "Backend delivery timeout on attempt "
                    f"{attempt}/{max_attempts}"
                )
                print(last_error_message, flush=True)

                if attempt >= max_attempts:
                    raise RuntimeError(
                        "Backend delivery failed after "
                        f"{max_attempts} attempts: timeout"
                    ) from error

                continue

            except requests.exceptions.ConnectionError as error:
                last_error_message = (
                    "Backend delivery connection failure on attempt "
                    f"{attempt}/{max_attempts}"
                )
                print(last_error_message, flush=True)

                if attempt >= max_attempts:
                    raise RuntimeError(
                        "Backend delivery failed after "
                        f"{max_attempts} attempts: connection failure"
                    ) from error

                continue

            status_code = backend_response.status_code
            response_text = backend_response.text

            if 200 <= status_code < 300:
                print(
                    "Backend delivery succeeded with HTTP "
                    f"{status_code}: {response_text}",
                    flush=True
                )
                return

            if 400 <= status_code < 500:
                error_message = (
                    "Backend delivery failed with HTTP "
                    f"{status_code}: {response_text}"
                )
                print(error_message, flush=True)
                raise RuntimeError(error_message)

            if 500 <= status_code < 600:
                last_error_message = (
                    "Backend delivery HTTP "
                    f"{status_code} on attempt {attempt}/{max_attempts}: "
                    f"{response_text}"
                )
                print(last_error_message, flush=True)

                if attempt >= max_attempts:
                    raise RuntimeError(
                        "Backend delivery failed after "
                        f"{max_attempts} attempts: HTTP {status_code}: "
                        f"{response_text}"
                    )

                continue

            error_message = (
                "Backend delivery failed with unexpected HTTP "
                f"{status_code}: {response_text}"
            )
            print(error_message, flush=True)
            raise RuntimeError(error_message)

    def predict_weather_audio(self, audio_clip):
        """
        Call with audio clip, it will call weather detection model running on model container
        """
        image, audio, sample_rate = self.weather_pipeline(audio_clip)

        image = tf.expand_dims(image, 0)

        image_list = image.numpy().tolist()

        data = json.dumps({"signature_name": "serving_default", "inputs": image_list})
        url = self.config['WEATHER_SERVER']
        headers = {"content-type": "application/json"}
        json_response = requests.post(url, data=data, headers=headers)
        model_result   = json.loads(json_response.text)
        predictions = model_result['outputs'][0]
        print("Weather Prediciton", predictions)
        #TODO: Map prediciton of appropriate class label
        return predictions


    def load_audio_file(self, file_path):
        wav, sr = librosa.load(file_path, sr=16000)
        return np.array([wav])

    def extract_features(self, model, X):
        features = []
        for wav in X:
            scores, embeddings, spectrogram = model(wav)
            features.append(embeddings.numpy().mean(axis=0))
        return np.array(features)

    def predict_on_audio(self, binary_audio):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio_file:
            with open(temp_audio_file.name, 'wb') as f:
                f.write(binary_audio)
            X_new = self.load_audio_file(temp_audio_file.name)
            X_new_features = self.extract_features(yamnet_model, X_new)

            predictions = model.predict(X_new_features)
            top_two_prob_indices = np.argsort(predictions[0])[-2:]
            top_two_prob_values = predictions[0][top_two_prob_indices]

            top_two_class_names = le.inverse_transform(top_two_prob_indices)

            return [(class_names[top_two_prob_indices[1-i]], top_two_prob_values[1-i]) for i in range(2)]

    def sound_event_detection(self, filepath, sample_rate):
        data, sr = librosa.load(filepath, sr=16000)
        frame_len = int(sr * 1)
        num_chunks = len(data) // frame_len
        chunks = [data[i*frame_len:(i+1)*frame_len] for i in range(num_chunks)]

        # Adding the last chunk which can be less than 1 second
        last_chunk = data[num_chunks*frame_len:]
        if len(last_chunk) > 0:
            chunks.append(last_chunk)

        animal_related_classes = [
            'Dog', 'Cat', 'Bird', 'Animal', 'Birdsong', 'Canidae', 'Feline', 'Livestock',
            'Rodents, Mice', 'Wild animals', 'Pets', 'Frogs', 'Insect', 'Snake',
            'Domestic animals, pets', 'crow'
        ]

        df_rows = []
        buffer = []
        start_time = None
        for cnt, frame_data in enumerate(chunks):
            frame_data = np.reshape(frame_data, (-1,)) # Flatten the array to 1D
            frame_data = np.array([frame_data]) # Wrapping it back into a 2D array
            outputs = yamnet(frame_data)
            yamnet_prediction = np.mean(outputs[0], axis=0)
            top2_i = np.argsort(yamnet_prediction)[::-1][:2]
            threshold=0.2
            if any(yamnet_prediction[np.where(yamnet_classes == cls)[0][0]] >= threshold for cls in animal_related_classes if cls in yamnet_classes):
                if start_time is None:
                    start_time = cnt
                buffer.append(frame_data)
            else:
                if start_time is not None:
                    segment_data = np.concatenate(buffer, axis=1)[0]
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio_file:
                        sf.write(temp_audio_file.name, segment_data, sr)
                        with open(temp_audio_file.name, 'rb') as binary_file:
                            top2_predictions = self.predict_on_audio(binary_file.read())

                    df_row = {'start_time': start_time, 'end_time': cnt}

                    for i, pred in enumerate(top2_predictions[:2]):
                        df_row[f'echonet_label_{i+1}'] = pred[0] if pred[0] is not None else None
                        df_row[f'echonet_confidence_{i+1}'] = pred[1] if pred[1] is not None else None

                    df_rows.append(df_row)
                    buffer = []
                    start_time = None

        # Handling the case where the last chunk contains an animal-related sound
        if start_time is not None:
            segment_data = np.concatenate(buffer, axis=1)[0]
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio_file:
                sf.write(temp_audio_file.name, segment_data, sr)
                with open(temp_audio_file.name, 'rb') as binary_file:
                    top2_predictions = self.predict_on_audio(binary_file.read())

            df_row = {'start_time': start_time, 'end_time': len(chunks)}

            for i, pred in enumerate(top2_predictions[:2]):
                df_row[f'echonet_label_{i+1}'] = pred[0] if pred[0] is not None else None
                df_row[f'echonet_confidence_{i+1}'] = pred[1] if pred[1] is not None else None

            df_rows.append(df_row)

        df = pd.DataFrame(df_rows)

        # keep right channel only
        if data.ndim == 2 and data.shape[0] == 2:
            data = data[1, :]

        # cast to float32 type
        data = data.astype(np.float32)

        return df, data

    def generate_random_location(self, lat, lon, min_distance, max_distance):
        # Generate a random direction in radians (0 to 2*pi)
        random_direction = random.uniform(0, 2 * 3.14159265359)

        # Generate a random distance between min and max distances
        random_distance = random.uniform(min_distance, max_distance) / 6371000 #Earth Radius

        # Calculate the latitude and longitude offsets
        lat_offset = random_distance * math.cos(random_direction)
        lon_offset = random_distance * math.sin(random_direction)

        # Calculate the new latitude and longitude
        new_lat = lat + lat_offset
        new_lon = lon + lon_offset

        return new_lat, new_lon

    ################################################################################################
    # IoT MQTT SUPPORT
    ################################################################################################
    def on_iot_connect(self, client, userdata, flags, rc):
        if rc == 0:
            print("IoT MQTT Connected successfully.")
            client.subscribe(self.config.get("IOT_MQTT_TOPIC", "iot/data/test"))
        else:
            print(f"IoT MQTT Connection failed with code {rc}")

    def on_iot_disconnect(self, client, userdata, rc):
        print("IoT MQTT Disconnected. Reconnecting...")
        connected = False
        while not connected:
            try:
                client.reconnect()
                connected = True
                print("IoT MQTT Reconnected.")
            except Exception:
                time.sleep(2)

    def on_iot_subscribe(self, client, userdata, mid, granted_qos):
        print(f"IoT MQTT Subscribed with mid {mid}, qos {granted_qos}")

    def _handle_edge_prediction(self, payload: dict):
        """Forward a pre-computed prediction from an edge-inference IoT device."""
        gps_data = payload.get("gps_data", {})
        lat = gps_data.get("lat")
        lon = gps_data.get("lon")
        if lat is None or lon is None:
            print("Edge prediction missing GPS coordinates, skipping.")
            return

        lla = {
            "latitude": float(lat),
            "longitude": float(lon),
            "altitude": 0.0,
        }
        audio_event = {
            "sourceType":         payload.get("sourceType", "real"),
            "timestamp":          payload.get("timestamp", str(int(time.time()))),
            "sensorId":           payload.get("sensor_id", "unknown_edge_node"),
            "microphoneLLA":      lla,
            "animalEstLLA":       lla,
            "animalTrueLLA":      lla,
            "animalLLAUncertainty": payload.get("gps_uncertainty", 10.0),
            "audioClip":          "",
        }
        species    = payload.get("species", "Unknown")
        confidence = payload.get("confidence", 0.0)
        print(f"Edge prediction received: {species} ({confidence}%)", flush=True)
        self.echo_api_send_detection_event(audio_event, 0, species, confidence)

    def on_iot_message(self, client, userdata, msg):
        print("Received IoT message...")
        try:
            payload = json.loads(msg.payload)

            # Edge-inference path: device already ran the model, just forward to API
            if payload.get("type") == "prediction":
                self._handle_edge_prediction(payload)
                return

            # Server-inference path: raw audio, run ML pipeline here
            if "audio_file" not in payload or not payload["audio_file"]:
                print("Invalid IoT payload: missing or empty audio_file.")
                return

            # Extract and validate GPS data
            gps_data = payload.get("gps_data", {})
            lat = gps_data.get("lat")
            lon = gps_data.get("lon")
            if lat is None or lon is None:
                print("Warning: IoT payload missing GPS coordinates, skipping.")
                return

            sensor_id = payload.get("sensor_id", "unknown_iot_sensor")
            timestamp = payload.get(
                "timestamp",
                str(int(time.time()))
            )

            # Decode audio from the IoT payload
            audio_binary = base64.b64decode(
                payload["audio_file"],
                validate=True
            )

            (
                predicted_class,
                predicted_probability,
                processed_audio,
                sample_rate,
                top_predictions
            ) = self.efficientnetv2_tflite_predict_from_audio_bytes(
                audio_binary
            )

            print(
                f"IoT Predicted class : {predicted_class}",
                flush=True
            )
            print(
                f"IoT Predicted probability : {predicted_probability}",
                flush=True
            )
            print(
                f"IoT Top predictions : {top_predictions}",
                flush=True
            )
            print(f"IoT Predicted class : {predicted_class}")
            print(f"IoT Predicted probability : {predicted_probability}")

            # Build audio_event in the format expected by echo_api_send_detection_event
            lla = {
                "latitude": float(lat),
                "longitude": float(lon),
                "altitude": 0.0,
            }
            audio_event = {
                "sourceType": payload.get("sourceType", "real"),
                "timestamp": timestamp,
                "sensorId": sensor_id,
                "microphoneLLA": lla,
                "animalEstLLA": lla,
                "animalTrueLLA": lla,
                "animalLLAUncertainty": payload.get("gps_uncertainty", 10.0),
                "audioClip": payload["audio_file"],
            }

            self.echo_api_send_detection_event(
                audio_event,
                sample_rate,
                predicted_class,
                predicted_probability)

        except Exception as e:
            print(f"IoT handler error: {e}", flush=True)

    def start_iot_mqtt_listener(self):
        print("Starting IoT MQTT listener...")
        iot_broker = self.config.get("IOT_MQTT_BROKER", "broker.hivemq.com")
        iot_port = self.config.get("IOT_MQTT_PORT", 1883)
        iot_client = paho.Client()
        iot_client.on_connect = self.on_iot_connect
        iot_client.on_disconnect = self.on_iot_disconnect
        iot_client.on_subscribe = self.on_iot_subscribe
        iot_client.on_message = self.on_iot_message
        connected = False
        while not connected:
            try:
                iot_client.connect(iot_broker, iot_port, 60)
                connected = True
            except Exception:
                time.sleep(2)
        iot_client.loop_start()

    ########################################################################################
    # Execute the main engine loop (which waits for messages to arrive from MQTT)
    ########################################################################################
    def execute(self):
        print("Engine started.")
        client = paho.Client()
        client.on_subscribe = self.on_subscribe
        client.on_message = self.on_message

        # retry connection until this succeeds
        connected = False
        while not connected:
            try:
                client.connect(self.config['MQTT_CLIENT_URL'], self.config['MQTT_CLIENT_PORT'])
                connected=True
            except:
                time.sleep(1)

        print(f'Subscribing to MQTT: {self.config["MQTT_CLIENT_URL"]} {self.config["MQTT_PUBLISH_URL"]}')
        client.subscribe(self.config['MQTT_PUBLISH_URL'])

        print("Loading species names")
        self.class_names = self.load_species_list()

        for cs in self.class_names:
            print(f" class name {cs}")

        # Start IoT listener AFTER class_names are loaded to avoid race condition
        self.start_iot_mqtt_listener()

        print("Engine waiting for audio to arrive...")
        client.loop_forever()


if __name__ == "__main__":

    engine = EchoEngine()
    engine.execute()
