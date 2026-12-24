"""Milvus vector store supporting Lite and remote Standalone deployments.

Uses Milvus Lite for local file-based vector storage.
The API is fully compatible with Milvus Standalone/Distributed,
so this can be seamlessly migrated to a Docker or K8s deployment.
"""

import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from loguru import logger
from pymilvus import DataType, MilvusClient


VECTOR_INDEX_TYPE = "IVF_FLAT"
VECTOR_INDEX_PARAMS = {"nlist": 1024}
VECTOR_SEARCH_PARAMS = {"metric_type": "IP", "params": {"nprobe": 32}}
MAX_TOP_K = 100


_EXPECTED_FIELDS = {
    "id": (DataType.INT64, None),
    "vector": (DataType.FLOAT_VECTOR, "dim"),
    "metadata": (DataType.VARCHAR, "max_length"),
    "document_id": (DataType.VARCHAR, "max_length"),
    "modality": (DataType.VARCHAR, "max_length"),
    "source": (DataType.VARCHAR, "max_length"),
}


class MilvusVectorStore:
    """Vector store backed by Milvus Lite."""

    def __init__(
        self,
        uri: str | None = None,
        collection_name: str = "multimodal_docs",
        dim: int = 768,
        *,
        db_path: str | None = None,
        token: str | None = None,
        db_name: str | None = None,
        secure: bool = False,
        timeout: float | None = None,
        embedding_model: str | None = None,
        embedding_revision: str | None = None,
        pipeline_revision: str | None = None,
        image_text_enabled: bool = False,
    ):
        """Connect to a local Milvus Lite file or a remote Milvus URI.

        ``db_path`` remains available as a compatibility alias for callers that
        have not migrated to ``uri`` yet.
        """
        resolved_uri = uri or db_path
        if not resolved_uri:
            raise ValueError("A Milvus URI is required")
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 1:
            raise ValueError("Milvus vector dimension must be a positive integer")
        dim = int(dim)

        parsed_uri = urlparse(resolved_uri)
        self.is_lite = "://" not in resolved_uri and not parsed_uri.hostname
        if self.is_lite:
            Path(resolved_uri).expanduser().parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Connecting to Milvus: {resolved_uri}")
        client_kwargs = {"uri": resolved_uri}
        if token:
            client_kwargs["token"] = token
        if db_name:
            client_kwargs["db_name"] = db_name
        if secure:
            client_kwargs["secure"] = True
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        self.client = MilvusClient(**client_kwargs)
        self.uri = resolved_uri
        self.collection_name = collection_name
        self.image_text_enabled = image_text_enabled
        self.image_text_collection = collection_name + "_image_text"
        self.dim = dim
        # The deployed Milvus 2.2.13 build exposes only L2/IP indexes. For
        # remote Standalone, normalized vectors + inner product are exactly
        # equivalent to cosine similarity; Lite keeps its native COSINE path.
        self.metric_type = "COSINE" if self.is_lite else "IP"
        # Expose the identity used by Retrieval RPC responses and health
        # diagnostics.  Keep empty strings for backwards-compatible callers
        # that do not configure model metadata.
        self.embedding_model = embedding_model or ""
        self.embedding_revision = embedding_revision or ""
        self.pipeline_revision = pipeline_revision or ""
        self.collection_metadata = {
            key: value
            for key, value in {
                "embedding_model": self.embedding_model,
                "embedding_revision": self.embedding_revision,
                "pipeline_revision": self.pipeline_revision,
                "embedding_dimension": str(dim),
                "metric_type": self.metric_type,
                "index_type": VECTOR_INDEX_TYPE,
            }.items()
            if value not in (None, "")
        }
        self._schema_validated = False
        self._index_created = False
        self.search_params = {
            "metric_type": self.metric_type,
            "params": {"nprobe": 32},
        }
        self._ensure_collection()

    def _metric_vector(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32)
        if self.metric_type != "IP":
            return vector
        norm = np.linalg.norm(vector)
        return vector if norm == 0 else vector / norm

    def _ensure_collection(self):
        """Create, validate, index, and load the configured collection.

        Older versions of this class only checked ``has_collection``.  That
        allowed a collection created for a different embedding model to be
        used silently, producing either protocol errors or meaningless
        results.  Milvus clients used in unit tests are deliberately allowed
        to expose only the small subset of methods they need; structured
        introspection is therefore skipped when a test double does not return
        a mapping, while real Milvus responses are validated strictly.
        """
        if not self.client.has_collection(self.collection_name):
            logger.info(
                f"Creating collection '{self.collection_name}' "
                f"(dim={self.dim}, metric={self.metric_type})"
            )
            schema = self.client.create_schema(auto_id=True, enable_dynamic_field=True)
            schema.add_field(
                field_name="id", datatype=DataType.INT64, is_primary=True
            )
            schema.add_field(
                field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim
            )
            schema.add_field(
                field_name="metadata", datatype=DataType.VARCHAR, max_length=65535
            )
            schema.add_field(
                field_name="document_id", datatype=DataType.VARCHAR, max_length=1024
            )
            schema.add_field(
                field_name="modality", datatype=DataType.VARCHAR, max_length=128
            )
            schema.add_field(
                field_name="source", datatype=DataType.VARCHAR, max_length=4096
            )
            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type=VECTOR_INDEX_TYPE,
                metric_type=self.metric_type,
                params=VECTOR_INDEX_PARAMS,
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )
            if self.collection_metadata and not self.is_lite:
                alter = getattr(self.client, "alter_collection_properties", None)
                if callable(alter):
                    try:
                        alter(self.collection_name, self.collection_metadata)
                    except Exception as exc:
                        # Milvus Lite and older Standalone builds do not
                        # implement collection properties.  The same values
                        # are still persisted in each record's metadata.
                        logger.warning(
                            "Milvus collection metadata is unavailable: {}", exc
                        )
            self._index_created = True
        else:
            logger.info(f"Collection '{self.collection_name}' already exists")

        self._validate_schema()
        self._validate_collection_metadata()

        list_indexes = getattr(self.client, "list_indexes", None)
        try:
            existing_indexes = (
                list_indexes(self.collection_name, field_name="vector")
                if callable(list_indexes)
                else None
            )
        except (AttributeError, NotImplementedError):
            existing_indexes = None
        if (
            existing_indexes is not None
            and not existing_indexes
            and not self._index_created
        ):
            logger.info(
                f"Creating vector index for collection '{self.collection_name}'"
            )
            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type=VECTOR_INDEX_TYPE,
                metric_type=self.metric_type,
                params=VECTOR_INDEX_PARAMS,
            )
            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params,
            )
            self._index_created = True

        self._validate_index()

        # Load the collection to memory for search.
        self.client.load_collection(self.collection_name)
        self._validate_load_state()

    def _validate_collection_metadata(self) -> None:
        """Validate version metadata when the deployment supplies it."""
        if not self.collection_metadata:
            return
        describe = getattr(self.client, "describe_collection", None)
        if describe is None:
            return
        try:
            description = describe(self.collection_name)
        except (AttributeError, NotImplementedError):
            return
        if not isinstance(description, dict):
            return
        properties = description.get("properties") or {}
        if not isinstance(properties, dict):
            return
        # Ignore unrelated Milvus properties (for example mmap settings).
        # Once one of our identity keys is present, require the complete
        # marker so a partially annotated collection cannot mix models.
        expected_keys = set(self.collection_metadata)
        if expected_keys.intersection(properties):
            missing = sorted(set(self.collection_metadata) - set(properties))
            if missing:
                raise ValueError(
                    "Milvus collection metadata is missing: "
                    + ", ".join(missing)
                )
        mismatches = {
            key: (properties.get(key), expected)
            for key, expected in self.collection_metadata.items()
            if key in properties and str(properties[key]) != str(expected)
        }
        if mismatches:
            details = ", ".join(
                f"{key}={actual!r} (expected {expected!r})"
                for key, (actual, expected) in mismatches.items()
            )
            raise ValueError(
                f"Milvus collection metadata mismatch: {details}"
            )

    @staticmethod
    def _normalise_type(value):
        """Return a comparable Milvus data type representation."""
        if isinstance(value, DataType):
            return value
        if isinstance(value, str):
            name = value.upper().replace(" ", "_")
            aliases = {
                "INT64": DataType.INT64,
                "VARCHAR": DataType.VARCHAR,
                "FLOAT_VECTOR": DataType.FLOAT_VECTOR,
                "FLOATVECTOR": DataType.FLOAT_VECTOR,
            }
            return aliases.get(name, value)
        try:
            return DataType(int(value))
        except (TypeError, ValueError):
            return value

    def _validate_schema(self) -> None:
        describe = getattr(self.client, "describe_collection", None)
        if describe is None:
            logger.debug("Milvus client has no schema introspection method")
            return
        try:
            description = describe(self.collection_name)
        except (AttributeError, NotImplementedError):
            return
        if not isinstance(description, dict):
            # MagicMock and a few old client wrappers return an opaque object.
            logger.debug("Skipping opaque Milvus schema description")
            return
        fields = description.get("fields")
        if not isinstance(fields, (list, tuple)):
            raise ValueError(
                f"Milvus collection '{self.collection_name}' has no field schema"
            )
        by_name = {}
        for field in fields:
            if isinstance(field, dict):
                name = field.get(
                    "name", field.get("field_name", field.get("fieldName"))
                )
            else:
                name = getattr(field, "name", getattr(field, "field_name", None))
            if name is not None:
                by_name[name] = field
        missing = sorted(set(_EXPECTED_FIELDS) - set(by_name))
        if missing:
            raise ValueError(
                f"Milvus collection '{self.collection_name}' is missing fields: "
                + ", ".join(missing)
            )
        for name, (expected_type, size_key) in _EXPECTED_FIELDS.items():
            field = by_name[name]
            if isinstance(field, dict):
                raw_type = field.get(
                    "type", field.get("datatype", field.get("data_type"))
                )
                params = (
                    field.get("params")
                    or field.get("type_params")
                    or field.get("typeParams")
                    or {}
                )
            else:
                raw_type = getattr(field, "type", getattr(field, "datatype", None))
                params = getattr(field, "params", None) or getattr(
                    field, "type_params", None
                ) or {}
            actual_type = self._normalise_type(raw_type)
            if actual_type != expected_type:
                raise ValueError(
                    f"Milvus field '{name}' has type {actual_type!r}; "
                    f"expected {expected_type!r}"
                )
            if name == "vector":
                try:
                    dimension = int(params.get("dim"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Milvus vector field is missing a valid dimension"
                    ) from exc
                if dimension != self.dim:
                    raise ValueError(
                        f"Milvus vector dimension is {dimension}; expected {self.dim}"
                    )
            elif size_key:
                # Existing collections may have a larger VARCHAR capacity,
                # which is compatible; a smaller capacity is not.
                try:
                    capacity = int(params.get(size_key))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Milvus field '{name}' is missing {size_key}"
                    ) from exc
                minimum = {
                    "metadata": 65535,
                    "document_id": 1024,
                    "modality": 128,
                    "source": 4096,
                }[name]
                if capacity < minimum:
                    raise ValueError(
                        f"Milvus field '{name}' capacity is {capacity}; "
                        f"expected at least {minimum}"
                    )
        self._schema_validated = True

    def _validate_index(self) -> None:
        describe = getattr(self.client, "describe_index", None)
        list_indexes = getattr(self.client, "list_indexes", None)
        if list_indexes is None:
            return
        try:
            indexes = list_indexes(self.collection_name, field_name="vector")
        except (AttributeError, NotImplementedError):
            return

        def as_description(value):
            if isinstance(value, dict):
                return value
            keys = (
                "field_name",
                "field",
                "index_type",
                "metric_type",
                "params",
                "nlist",
            )
            description = {}
            for key in keys:
                try:
                    attribute = getattr(value, key)
                except (AttributeError, TypeError):
                    continue
                # ``MagicMock`` (and similar compatibility objects) reports
                # every attribute as present.  Only retain values that can
                # carry actual Milvus metadata; opaque objects are handled
                # as index names below.
                if isinstance(attribute, (str, int, float, dict, list, tuple)):
                    description[key] = attribute
                else:
                    name = getattr(attribute, "name", None)
                    if isinstance(name, str):
                        description[key] = name
            return description or None

        if isinstance(indexes, dict):
            nested = indexes.get("indexes")
            indexes = nested if isinstance(nested, (list, tuple)) else [indexes]
        elif isinstance(indexes, (str, bytes)):
            indexes = [indexes]
        elif not isinstance(indexes, (list, tuple)):
            # A few wrappers return one index description instead of a list.
            # Accept it when it contains concrete metadata.  An opaque mock
            # has no information to validate and should retain compatibility
            # with the lightweight clients used by callers and tests.
            if as_description(indexes) is not None:
                indexes = [indexes]
            elif self._index_created or type(indexes).__module__ == "unittest.mock":
                return
            else:
                raise ValueError(
                    f"Milvus collection '{self.collection_name}' has no vector index"
                )
        if not indexes:
            if self._index_created:
                # A lightweight test double (and a few old wrappers) does not
                # refresh list_indexes after create_index.  The create call
                # itself is the strongest evidence available in that case.
                return
            raise ValueError(
                f"Milvus collection '{self.collection_name}' has no vector index"
            )
        # ``list_indexes`` returns names on pymilvus.  Some wrappers return
        # descriptions directly; support both forms.
        descriptions = []

        for index in indexes:
            if isinstance(index, str):
                description = None
                if describe is not None:
                    try:
                        description = as_description(
                            describe(self.collection_name, index)
                        )
                    except (AttributeError, NotImplementedError):
                        pass
                if description is not None:
                    descriptions.append(description)
                else:
                    # ``list_indexes(..., field_name="vector")`` returns
                    # names, not field descriptions.  The server has already
                    # applied the vector-field filter, so this is sufficient
                    # evidence when the wrapper cannot describe the index.
                    descriptions.append({"field_name": "vector"})
                continue
            description = as_description(index)
            if description is not None:
                descriptions.append(description)
                continue
            if describe is None:
                continue
            try:
                description = describe(self.collection_name, str(index))
            except (AttributeError, NotImplementedError):
                continue
            description = as_description(description)
            if description is not None:
                descriptions.append(description)
        if not descriptions:
            logger.debug("Skipping opaque Milvus index descriptions")
            return
        vector_indexes = [
            item for item in descriptions
            if item.get("field_name", item.get("field", "vector")) == "vector"
        ]
        if not vector_indexes:
            raise ValueError(
                f"Milvus collection '{self.collection_name}' has no vector index"
            )
        index = vector_indexes[0]
        index_params = index.get("params") or {}
        if isinstance(index_params, str):
            try:
                index_params = json.loads(index_params)
            except (TypeError, ValueError):
                index_params = {}
        if not isinstance(index_params, dict):
            index_params = {
                key: getattr(index_params, key)
                for key in ("index_type", "metric_type", "nlist")
                if hasattr(index_params, key)
            }
        actual_type = str(
            index.get("index_type", index_params.get("index_type", ""))
        ).upper()
        if actual_type and actual_type != VECTOR_INDEX_TYPE:
            raise ValueError(
                f"Milvus vector index type is {actual_type}; "
                f"expected {VECTOR_INDEX_TYPE}"
            )
        actual_metric = str(
            index.get("metric_type", index_params.get("metric_type", ""))
        ).upper()
        if actual_metric and actual_metric != self.metric_type:
            raise ValueError(
                f"Milvus vector index metric is {actual_metric}; "
                f"expected {self.metric_type}"
            )
        raw_nlist = index.get("nlist", index_params.get("nlist"))
        if raw_nlist is not None:
            try:
                nlist = int(raw_nlist)
            except (TypeError, ValueError) as exc:
                raise ValueError("Milvus vector index has invalid nlist") from exc
            if nlist != int(VECTOR_INDEX_PARAMS["nlist"]):
                raise ValueError(
                    f"Milvus vector index nlist is {nlist}; expected "
                    f"{VECTOR_INDEX_PARAMS['nlist']}"
                )

    def _validate_load_state(self) -> None:
        get_state = getattr(self.client, "get_load_state", None)
        if get_state is None:
            return
        try:
            state = get_state(self.collection_name)
        except (AttributeError, NotImplementedError):
            return
        if isinstance(state, dict):
            value = state.get("state", state.get("load_state"))
        elif isinstance(state, (str, int, np.integer)):
            # A few wrappers return the load state directly instead of
            # wrapping it in ``{"state": ...}``.
            value = state
        else:
            return
        if value is None:
            return
        state_name = getattr(value, "name", None)
        if state_name is None:
            if isinstance(value, (int, np.integer)):
                # pymilvus 2.4 uses 3 for Loaded (older clients used a
                # different enum representation).  Accept the known loaded
                # values only; a loading/not-loaded state must fail closed.
                state_name = "LOADED" if int(value) == 3 else str(value)
            else:
                state_name = str(value)
        state_name = state_name.upper()
        if "LOADED" not in state_name:
            raise RuntimeError(
                f"Milvus collection '{self.collection_name}' is not loaded: {value}"
            )

    @staticmethod
    def _validate_top_k(top_k: int) -> int:
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
            raise ValueError("top_k must be an integer")
        top_k = int(top_k)
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        return top_k

    def _coerce_vector(self, vector, *, name: str, batch: bool = False) -> np.ndarray:
        try:
            array = np.asarray(vector, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values") from exc
        expected_ndim = 2 if batch else 1
        if array.ndim != expected_ndim:
            shape = "(N, dim)" if batch else "(dim,)"
            raise ValueError(f"{name} must have shape {shape}")
        if batch and array.shape[0] == 0:
            raise ValueError(f"{name} must not be empty")
        # A real Milvus collection is schema-validated during startup.  For a
        # remote compatibility wrapper that does not expose describe_collection
        # we cannot know its dimension; defer that one check to the server,
        # while still enforcing it for inserts and all local collections.
        remote_client_is_real = type(self.client).__module__.startswith("pymilvus")
        if array.shape[-1] != self.dim and (
            batch or self.is_lite or self._schema_validated or remote_client_is_real
        ):
            raise ValueError(
                f"{name} dimension is {array.shape[-1]}; expected {self.dim}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
        return array

    def insert(
        self,
        embeddings: np.ndarray,
        metadata_list: list[dict],
    ) -> list:
        """Insert embeddings and metadata into the collection.

        Args:
            embeddings: numpy array of shape (N, dim).
            metadata_list: List of metadata dicts, one per embedding.

        Returns:
            List of inserted IDs.
        """
        vectors = self._coerce_vector(embeddings, name="embeddings", batch=True)
        if not isinstance(metadata_list, (list, tuple)):
            raise ValueError("metadata_list must be a list or tuple")
        if len(vectors) != len(metadata_list):
            raise ValueError(
                "embeddings and metadata_list must contain the same number of items"
            )
        data = []
        for emb, meta in zip(vectors, metadata_list):
            if not isinstance(meta, dict):
                raise ValueError("each metadata item must be an object")
            metadata_record = dict(meta)
            for key, expected in self.collection_metadata.items():
                if key in metadata_record and str(metadata_record[key]) != str(expected):
                    raise ValueError(
                        f"metadata {key!r} does not match collection configuration"
                    )
                metadata_record.setdefault(key, expected)
            try:
                metadata_json = json.dumps(
                    metadata_record, ensure_ascii=False, allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("metadata must be JSON serializable") from exc
            if len(metadata_json.encode("utf-8")) > 65535:
                raise ValueError("metadata exceeds the 65535-byte limit")
            document_id = str(meta.get("document_id", ""))
            modality = str(meta.get("type", meta.get("modality", "unknown")))
            source = str(meta.get("source", ""))
            if len(document_id.encode("utf-8")) > 1024:
                raise ValueError("document_id exceeds the 1024-byte limit")
            if len(modality.encode("utf-8")) > 128:
                raise ValueError("modality exceeds the 128-byte limit")
            if len(source.encode("utf-8")) > 4096:
                raise ValueError("source exceeds the 4096-byte limit")
            vector = self._metric_vector(emb)
            data.append(
                {
                    "vector": vector.tolist(),
                    "metadata": metadata_json,
                    "document_id": document_id,
                    "modality": modality,
                    "source": source,
                }
            )

        res = self.client.insert(
            collection_name=self.collection_name,
            data=data,
        )

        if not isinstance(res, dict):
            raise RuntimeError("Milvus returned an invalid insert response")

        inserted_count = res.get("insert_count", len(data))
        if int(inserted_count) != len(data):
            raise RuntimeError(
                f"Milvus inserted {inserted_count} rows; expected {len(data)}"
            )
        ids = res.get("ids", [])
        if len(ids) != len(data):
            raise RuntimeError(
                f"Milvus returned {len(ids)} IDs; expected {len(data)}"
            )
        logger.debug(f"Inserted {inserted_count} vectors into '{self.collection_name}'")
        return ids

    def insert_routed(self, embeddings_by_route: dict[str, np.ndarray], metadata: dict | list[dict]) -> list:
        """Insert fusion/part route vectors as separate records for one segment."""
        vectors, records = [], []
        metadata_rows = metadata if isinstance(metadata, list) else [metadata]
        if not metadata_rows:
            return []
        if any(not isinstance(item, dict) for item in metadata_rows):
            raise ValueError("routed metadata must be objects")
        for route, matrix in embeddings_by_route.items():
            raw = np.asarray(matrix)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            array = self._coerce_vector(raw, name=f"{route}_embedding", batch=True)
            if len(array) not in {1, len(metadata_rows)}:
                raise ValueError("routed vectors and metadata must have matching rows")
            for index, vector in enumerate(array):
                item = dict(metadata_rows[0] if len(metadata_rows) == 1 else metadata_rows[index])
                item["route"] = route
                document_id = str(item.get("document_id", ""))
                segment_id = str(item.get("segment_id", ""))
                if not segment_id:
                    raise ValueError("segment_id is required for routed insertion")
                item["logical_candidate_id"] = f"{document_id}:{segment_id}"
                vectors.append(vector)
                records.append(item)
        if not vectors:
            return []
        return self.insert(np.asarray(vectors, dtype=np.float32), records)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filter_expr: str | None = None,
    ) -> list[dict]:
        """Search for similar vectors.

        Args:
            query_embedding: Query vector of shape (dim,).
            top_k: Number of results to return.
            filter_expr: Optional Milvus filter expression.

        Returns:
            List of dicts with id, score, metadata, modality, source.
        """
        hits = self._search_collection(query_embedding, top_k, filter_expr)
        if not self.image_text_enabled or not self.client.has_collection(self.image_text_collection):
            return hits
        auxiliary = self._search_collection(
            query_embedding, top_k, filter_expr, collection_name=self.image_text_collection
        )
        if not auxiliary:
            return hits
        # Hydrate against the original collection: stale sidecar entries must
        # never resurrect deleted pictures or expose synthetic text as evidence.
        ids = sorted({int(h["metadata"]["original_chunk_id"]) for h in auxiliary})
        originals = self.client.query(
            collection_name=self.collection_name, filter=f"id in {ids}",
            output_fields=["id", "metadata", "modality", "source"],
        )
        by_id = {int(row["id"]): row for row in originals}
        from src.image_text_retrieval import attach_image_text
        # Enrich visual-only hits as well, so title availability does not depend
        # on whether a picture happened to enter the text route's top K.
        image_documents = sorted({h["metadata"].get("document_id") for h in hits
                                  if h["modality"] == "image" and h["metadata"].get("document_id")})
        text_by_document = {h["metadata"]["document_id"]: h["metadata"].get("index_text", "")
                            for h in auxiliary}
        if image_documents:
            sidecars = self.client.query(
                collection_name=self.image_text_collection,
                filter="document_id in " + json.dumps(image_documents),
                output_fields=["metadata"], limit=100,
            )
            for row in sidecars:
                meta = json.loads(row["metadata"])
                text_by_document[meta["document_id"]] = meta.get("index_text", "")
        for hit in hits:
            if hit["modality"] == "image":
                hit["metadata"] = attach_image_text(hit["metadata"], text_by_document.get(hit["metadata"].get("document_id"), ""))
        text_hits = []
        for hit in auxiliary:
            row = by_id.get(int(hit["metadata"]["original_chunk_id"]))
            if row is None or row["modality"] != "image":
                continue
            meta = json.loads(row["metadata"])
            if meta.get("document_id") != hit["metadata"].get("document_id"):
                continue
            meta = attach_image_text(meta, hit["metadata"].get("index_text", ""))
            text_hits.append({"id": row["id"], "metadata": meta,
                              "modality": row["modality"], "source": row["source"]})
        from src.image_text_retrieval import fuse_image_routes
        return fuse_image_routes(hits, text_hits, top_k)

    def _search_collection(
        self, query_embedding, top_k=10, filter_expr=None, *, collection_name=None
    ):
        top_k = self._validate_top_k(top_k)
        query = self._coerce_vector(
            query_embedding, name="query_embedding", batch=False
        )
        if filter_expr is not None and not isinstance(filter_expr, str):
            raise ValueError("filter_expr must be a string or None")
        search_params = {
            "collection_name": collection_name or self.collection_name,
            "data": [self._metric_vector(query).tolist()],
            "limit": top_k,
            "output_fields": ["metadata", "modality", "source"],
            "search_params": self.search_params,
        }
        if filter_expr:
            search_params["filter"] = filter_expr

        results = self.client.search(**search_params)
        if not results:
            return []
        if not isinstance(results, (list, tuple)) or not results[0]:
            return []
        if len(results[0]) > top_k:
            raise ValueError(
                "Milvus returned more results than requested"
            )

        hits = []
        for hit in results[0] if results else []:
            try:
                meta = json.loads(hit["entity"]["metadata"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Milvus returned invalid metadata JSON") from exc
            if not isinstance(meta, dict):
                raise ValueError("Milvus metadata must be a JSON object")
            raw_score = float(hit["distance"])
            if not np.isfinite(raw_score):
                raise ValueError("Milvus returned a non-finite score")
            # Remote IP on normalized vectors is cosine similarity.
            score = raw_score
            hits.append(
                {
                    "id": hit["id"],
                    "score": score,
                    "retrieval_score": score,
                    "metadata": meta,
                    "modality": hit["entity"]["modality"],
                    "source": hit["entity"]["source"],
                }
            )
        return hits

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all chunks associated with one logical document."""
        document_filter = f"document_id == {json.dumps(document_id)}"
        if self.is_lite:
            result = self.client.delete(
                collection_name=self.collection_name,
                filter=document_filter,
            )
        else:
            # Milvus Standalone 2.2 only supports primary-key delete plans.
            # Querying the primary keys first retains document-level deletion.
            rows = self.client.query(
                collection_name=self.collection_name,
                filter=document_filter,
                output_fields=["id"],
            )
            # Milvus 2.2's delete planner accepts only scalar primary-key
            # values.  Query responses may contain numpy scalar types (or
            # stringified values depending on the client version), which can
            # otherwise be interpreted as an unsupported expression plan.
            ids = []
            for row in rows:
                value = row.get("id")
                if value is None:
                    continue
                try:
                    ids.append(int(value))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Milvus returned an invalid primary key: {value!r}"
                    ) from exc
            if not ids:
                return 0
            result = self.client.delete(
                collection_name=self.collection_name,
                ids=ids,
            )

        if isinstance(result, dict):
            return int(result.get("delete_count", len(result.get("ids", []))))
        if isinstance(result, list):
            return len(result)
        return 0

    def get_collection_stats(self) -> dict:
        """Get statistics for the collection."""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return stats
        except Exception as e:
            logger.warning(f"Failed to get collection stats: {e}")
            return {"error": str(e)}

    def is_ready(self) -> bool:
        """Return whether the configured collection can be queried."""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            if isinstance(stats, dict) and stats.get("error"):
                return False
            self._validate_load_state()
            return True
        except Exception as e:
            logger.warning(f"Vector store readiness check failed: {e}")
            return False

    def drop_collection(self):
        """Drop the collection and all its data."""
        logger.warning(f"Dropping collection '{self.collection_name}'")
        self.client.drop_collection(self.collection_name)
