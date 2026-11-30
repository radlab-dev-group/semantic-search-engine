import django
from django.db import models

from sse_api.system.models import OrganisationUser, OrganisationGroup, Organisation

from sse_api.core.validation import (
    COLLECTION_SCOPED_SEARCH_OPTIONS,
    PER_COLLECTION_SEARCH_OPTIONS_KEY,
)

from sse_api.data.core.constants import (
    CHUNKING_METADATA_KEY,
    COLLECTION_SHARING_PERMISSIONS,
    DEFAULT_MAX_TOKENS_IN_CHUNK,
    DEFAULT_NUMBER_OF_OVERLAP_TOKENS,
    DEFAULT_SHARING_PERMISSION,
    GENERATION_OPTIONS_METADATA_KEY,
    GLOBAL_DEFAULT_GENERATION_OPTIONS,
    GLOBAL_DEFAULT_SEARCH_OPTIONS,
    JOB_STATUS_QUEUED,
    JOB_TERMINAL_STATUSES,
    MAX_TOKENS_IN_CHUNK_KEY,
    NUMBER_OF_OVERLAP_TOKENS_KEY,
    SEARCH_OPTIONS_METADATA_KEY,
    SHARING_PERMISSION_WRITE,
    SHARING_SCOPE_GROUPS,
    SHARING_SCOPE_ORGANISATION,
    SHARING_SCOPE_PRIVATE,
    SHARING_SCOPE_USERS,
    STRICT_CHUNKING_METADATA_KEY,
)


class CollectionOfDocuments(models.Model):
    """
    Collection of documents
    """

    # pk: auto id

    name = models.TextField(null=False)
    display_name = models.TextField(null=False)

    description = models.TextField(null=True)
    model_embedder = models.TextField(null=True)
    model_reranker = models.TextField(null=True)
    model_embedder_vector_size = models.IntegerField(null=True)
    embedder_index_type = models.TextField(null=True)
    embedder_index_params = models.TextField(null=True)
    embedder_search_params = models.TextField(null=True)

    # Settings which belong to the collection as a whole and must not drift
    # from one upload to another. Currently: how its documents are split into
    # chunks, and whether that chunking is enforced on every indexing call.
    metadata_json = models.JSONField(null=True)

    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)

    created_by = models.ForeignKey(
        OrganisationUser, on_delete=models.PROTECT, null=False
    )
    visible_to_groups = models.ManyToManyField(OrganisationGroup)
    shared_with_organisation = models.BooleanField(default=False, null=False)
    visible_to_users = models.ManyToManyField(
        OrganisationUser,
        related_name="shared_collections",
        blank=True,
    )
    shared_permission = models.TextField(null=True, default=None)

    class Meta:
        unique_together = ("name", "created_by")

    def is_owned_by(self, user: OrganisationUser | None) -> bool:
        """Whether ``user`` is the creator/owner of this collection."""
        return user is not None and self.created_by_id == user.pk

    def shared_usernames(self) -> list[str]:
        """Sorted logins of individual users this collection is shared with."""
        return sorted(
            u.auth_user.username
            for u in self.visible_to_users.all()
            if u.auth_user_id is not None
        )

    def shared_group_names(self) -> list[str]:
        """Sorted names of organisation groups this collection is shared with."""
        return sorted(g.group_name for g in self.visible_to_groups.all())

    def effective_shared_permission(self) -> str:
        """
        Effective permission granted to non-owner users who can see the collection.

        Collections shared via legacy ``visible_to_groups`` without an explicit
        ``shared_permission`` keep write access for backward compatibility;
        otherwise ``DEFAULT_SHARING_PERMISSION`` (``read``) is used.
        """
        if self.shared_permission in COLLECTION_SHARING_PERMISSIONS:
            return self.shared_permission
        if self.shared_group_names():
            return SHARING_PERMISSION_WRITE
        return DEFAULT_SHARING_PERMISSION

    def can_user_write(self, user: OrganisationUser | None) -> bool:
        """
        Whether ``user`` may upload files and index texts into the collection.
        """
        if user is None:
            return False
        if self.is_owned_by(user):
            return True
        return self.effective_shared_permission() == SHARING_PERMISSION_WRITE

    def sharing_payload(self, for_owner: bool = True) -> dict:
        """Serialisable summary of how the collection is shared."""
        usernames = self.shared_usernames()
        groups = self.shared_group_names()
        if self.shared_with_organisation:
            scope = SHARING_SCOPE_ORGANISATION
        elif usernames:
            scope = SHARING_SCOPE_USERS
        elif groups:
            scope = SHARING_SCOPE_GROUPS
        else:
            scope = SHARING_SCOPE_PRIVATE
        return {
            "scope": scope,
            "shared_with_organisation": bool(self.shared_with_organisation),
            "shared_users": usernames if for_owner else [],
            "shared_users_count": len(usernames),
            "shared_groups": groups if for_owner else [],
            "permission": self.effective_shared_permission(),
        }

    def chunking(self) -> dict:
        """
        Chunking declared for this collection.

        Returns
        -------
        dict
            ``{"max_tokens_in_chunk": int, "number_of_overlap_tokens": int}``
            or an empty dictionary when the collection was created before this
            setting existed. Callers which need usable numbers instead should
            use :meth:`chunking_with_defaults`.
        """
        metadata = self.metadata_json
        if not isinstance(metadata, dict):
            return {}
        chunking = metadata.get(CHUNKING_METADATA_KEY)
        return chunking if isinstance(chunking, dict) else {}

    def chunking_with_defaults(self) -> dict:
        """
        Chunking of the collection, filled with the global defaults.

        Returns
        -------
        dict
            Always the complete pair of ``max_tokens_in_chunk`` and
            ``number_of_overlap_tokens``.
        """
        chunking = self.chunking()
        return {
            MAX_TOKENS_IN_CHUNK_KEY: chunking.get(
                MAX_TOKENS_IN_CHUNK_KEY, DEFAULT_MAX_TOKENS_IN_CHUNK
            ),
            NUMBER_OF_OVERLAP_TOKENS_KEY: chunking.get(
                NUMBER_OF_OVERLAP_TOKENS_KEY, DEFAULT_NUMBER_OF_OVERLAP_TOKENS
            ),
        }

    def set_chunking(self, max_tokens_in_chunk: int, number_of_overlap_tokens: int):
        """
        Remember how the texts of this collection are split into chunks.

        The values are not validated here; ``sse_api.data.controllers.chunking``
        does it together with the limit of the embedder of the collection.

        Parameters
        ----------
        max_tokens_in_chunk : int
            Size of a chunk in tokens.
        number_of_overlap_tokens : int
            Number of tokens repeated between neighbouring chunks.
        """
        metadata = (
            dict(self.metadata_json) if isinstance(self.metadata_json, dict) else {}
        )
        metadata[CHUNKING_METADATA_KEY] = {
            MAX_TOKENS_IN_CHUNK_KEY: int(max_tokens_in_chunk),
            NUMBER_OF_OVERLAP_TOKENS_KEY: int(number_of_overlap_tokens),
        }
        self.metadata_json = metadata

    @property
    def strict_chunking(self) -> bool:
        """
        Whether indexing has to refuse texts split differently than declared.
        """
        metadata = self.metadata_json
        if not isinstance(metadata, dict):
            return False
        return bool(metadata.get(STRICT_CHUNKING_METADATA_KEY))

    @strict_chunking.setter
    def strict_chunking(self, value: bool):
        metadata = (
            dict(self.metadata_json) if isinstance(self.metadata_json, dict) else {}
        )
        metadata[STRICT_CHUNKING_METADATA_KEY] = bool(value)
        self.metadata_json = metadata

    # ------------------------------------------------------------------
    # Search and generation profile of the collection
    #
    # A collection decides once how it is searched and which language model
    # answers about it; a request may override a single value without having
    # to repeat the whole profile every time.
    # ------------------------------------------------------------------
    def _profile(self, key: str) -> dict:
        """Saved profile of the collection, ``{}`` when it has none."""
        metadata = self.metadata_json
        if not isinstance(metadata, dict):
            return {}
        profile = metadata.get(key)
        return profile if isinstance(profile, dict) else {}

    def _store_profile(self, key: str, options: dict) -> None:
        """Remember ``options`` as the profile ``key`` of the collection."""
        metadata = (
            dict(self.metadata_json) if isinstance(self.metadata_json, dict) else {}
        )
        metadata[key] = dict(options)
        self.metadata_json = metadata

    def default_search_options(self) -> dict:
        """
        Search options saved on the collection, without any defaults.

        Returns
        -------
        dict
            The ``default_search_options`` entry of ``metadata_json``, or
            ``{}`` when the collection declares none.
        """
        return self._profile(SEARCH_OPTIONS_METADATA_KEY)

    def search_options_with_defaults(self) -> dict:
        """Search options of the collection completed with the global ones."""
        options = dict(GLOBAL_DEFAULT_SEARCH_OPTIONS)
        options.update(self.default_search_options())
        return options

    def set_default_search_options(self, search_options: dict) -> None:
        """Save ``search_options`` as the search profile of the collection."""
        self._store_profile(SEARCH_OPTIONS_METADATA_KEY, search_options)

    def default_generation_options(self) -> dict:
        """Generation options saved on the collection, without any defaults."""
        return self._profile(GENERATION_OPTIONS_METADATA_KEY)

    def generation_options_with_defaults(self) -> dict:
        """Generation options of the collection completed with the global ones."""
        options = dict(GLOBAL_DEFAULT_GENERATION_OPTIONS)
        options.update(self.default_generation_options())
        return options

    def set_default_generation_options(self, generation_options: dict) -> None:
        """Save ``generation_options`` as the RAG profile of the collection."""
        self._store_profile(GENERATION_OPTIONS_METADATA_KEY, generation_options)

    @property
    def default_generative_model(self) -> str:
        """Language model this collection answers with, ``""`` when unset."""
        return self.default_generation_options().get("generative_model") or ""

    def apply_search_defaults(self, options: dict | None) -> dict:
        """
        ``options`` of a request completed with the profile of the collection.

        A value sent by the client always wins; a missing or ``None`` value
        falls back to the collection, and the collection falls back to the
        global defaults.

        Scope filters named for *this* collection in the per-collection map
        (``collection_search_options[<name>]``, e.g. its own categories) win
        over the flat filters of the request; entries of other collections
        are ignored, and the map itself is not passed on to the engine.
        """
        effective = self.search_options_with_defaults()
        for key, value in (options or {}).items():
            if value is not None:
                effective[key] = value
        per_collection = effective.pop(PER_COLLECTION_SEARCH_OPTIONS_KEY, None)
        if isinstance(per_collection, dict):
            entry = per_collection.get(self.name)
            if isinstance(entry, dict):
                for key, value in entry.items():
                    if key in COLLECTION_SCOPED_SEARCH_OPTIONS and value is not None:
                        effective[key] = value
        return effective

    def apply_generation_defaults(self, options: dict | None) -> dict:
        """
        ``options`` of a request completed with the profile of the collection.

        Only what the collection really saved fills the gaps here, not the
        global defaults of :data:`GLOBAL_DEFAULT_GENERATION_OPTIONS`: the
        sampling parameters of a model belong to the model configuration,
        and injecting them into a request which never mentioned them would
        silently change the answers of every existing deployment.  Use
        :meth:`generation_options_with_defaults` to show a complete set to a
        client.
        """
        effective = dict(self.default_generation_options())
        for key, value in (options or {}).items():
            if value is not None and value != "":
                effective[key] = value
        return effective


class UploadedDocuments(models.Model):
    """
    Paths to directories where files were uploaded.
    """

    # pk: auto-id
    dir_hash = models.TextField(null=False, unique=True)
    dir_path = models.TextField(null=False)

    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)
    is_indexed = models.BooleanField(default=False, null=False)

    begin_indexing_time = models.DateTimeField(null=True)
    end_indexing_time = models.DateTimeField(null=True)
    number_of_uploaded_documents = models.IntegerField(null=True)
    number_of_indexed_documents_rel_db = models.IntegerField(null=True)
    number_of_indexed_documents_vec_db = models.IntegerField(null=True)

    uploaded_by = models.ForeignKey(
        OrganisationUser, on_delete=models.PROTECT, null=False
    )


class Document(models.Model):
    # pk: auto-id
    name = models.TextField(null=False)

    collection = models.ForeignKey(
        CollectionOfDocuments, on_delete=models.PROTECT, null=False
    )

    # Path to file is unique, in case when file comes from same path
    # but different machines, then path have to be set as:
    # machine.url:/path/to/file
    path = models.TextField(null=False)
    relative_path = models.TextField(null=False)
    # Any Hash calculated on the document, f.e. md5 of stringify metadata_json
    document_hash = models.TextField(null=False)
    # Use document during search
    use_in_search = models.BooleanField(default=True, null=False)

    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)

    category = models.TextField(null=True)
    metadata_json = models.JSONField(null=True)
    upload_process = models.ForeignKey(
        UploadedDocuments, on_delete=models.PROTECT, null=True
    )

    # Indexing of a document is tracked one document at a time, so a client can
    # tell which document is already in the vector database and how many are
    # still waiting.  ``None`` means "unknown": the document was indexed
    # before this bookkeeping existed.
    indexing_status = models.TextField(null=True)
    indexing_job = models.ForeignKey(
        "IndexingJob", on_delete=models.SET_NULL, null=True, related_name="documents"
    )

    added_by = models.ForeignKey(
        OrganisationUser, on_delete=models.PROTECT, null=False
    )

    visible_to_groups = models.ManyToManyField(OrganisationGroup)

    class Meta:
        unique_together = ("name", "collection", "path", "document_hash")


class IndexingJob(models.Model):
    """
    One indexing request (uploaded files or pasted texts) and its progress.

    The row is created before the work starts and is updated by the queue (or
    by the request itself when ``use_celery`` is off), so the counters are
    always readable, also after a restart of the API or of a worker.
    """

    # pk: auto-id

    collection = models.ForeignKey(
        CollectionOfDocuments, on_delete=models.CASCADE, related_name="indexing_jobs"
    )
    # Upload process of the files; pasted texts do not have one.
    upload_process = models.ForeignKey(
        UploadedDocuments,
        on_delete=models.SET_NULL,
        null=True,
        related_name="indexing_jobs",
    )

    # ``files`` or ``texts``.
    kind = models.TextField(null=False)
    # ``queued`` / ``preparing`` / ``indexing`` / ``completed`` / ``partial`` /
    # ``failed``.
    status = models.TextField(null=False, default=JOB_STATUS_QUEUED)

    # Options the documents have to be indexed with; the task may not read the
    # request of the upload anymore.
    indexing_options = models.JSONField(null=True)
    # Request data needed by workers: pasted ``texts`` or upload ``file_metadata``.
    request_payload = models.JSONField(null=True)

    total_documents = models.IntegerField(null=True)
    documents_indexed = models.IntegerField(default=0, null=False)
    documents_failed = models.IntegerField(default=0, null=False)
    documents_skipped = models.IntegerField(default=0, null=False)

    # Name of the document the worker is working on right now.
    current_document = models.TextField(null=True)
    error_message = models.TextField(null=True)

    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)
    started_on = models.DateTimeField(null=True)
    finished_on = models.DateTimeField(null=True)
    created_by = models.ForeignKey(
        OrganisationUser, on_delete=models.PROTECT, null=False
    )

    @property
    def is_finished(self) -> bool:
        """Whether the job will not change anymore."""
        return self.status in JOB_TERMINAL_STATUSES

    @property
    def documents_processed(self) -> int:
        return (
            self.documents_indexed + self.documents_failed + self.documents_skipped
        )

    def percent(self) -> int:
        """Share of the processed documents, ``0`` while it is not known."""
        total = self.total_documents or 0
        if not total:
            return 0
        return min(100, int(round(100.0 * self.documents_processed / total)))


class DocumentPage(models.Model):
    # pk: auto-id
    page_number = models.IntegerField(null=False)
    document = models.ForeignKey(Document, on_delete=models.PROTECT, null=False)

    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)

    class Meta:
        unique_together = ("document", "page_number")


class DocumentPageText(models.Model):
    # pk: auto - id
    text_number = models.IntegerField(null=False)
    page = models.ForeignKey(DocumentPage, on_delete=models.PROTECT, null=False)

    text_str = models.TextField(null=False)
    text_str_clear = models.TextField(null=True)
    text_hash = models.TextField(null=False)
    text_chunk_type = models.TextField(null=False)
    language = models.TextField(null=False)

    metadata_json = models.JSONField(null=True)

    # When document is merged to single page and split to f.e. tokens chunks
    # this field may be helpful to connect chunks from merged document to chunks
    # prepared from proper pages -- then each chunk may be mapped to other
    paged_text = models.ForeignKey(
        "DocumentPageText", on_delete=models.PROTECT, null=True
    )

    class Meta:
        unique_together = ("text_number", "page", "text_chunk_type")


class CollectionOfQueryTemplates(models.Model):
    """
    Collection of templates
    """

    # pk: auto id
    name = models.TextField(null=False)
    created_on = models.DateTimeField(default=django.utils.timezone.now, null=False)
    organisation = models.ForeignKey(
        Organisation, on_delete=models.PROTECT, null=False
    )

    class Meta:
        unique_together = ("name", "organisation")


class QueryTemplateGrammar(models.Model):
    template_collection = models.OneToOneField(
        CollectionOfQueryTemplates, on_delete=models.PROTECT, null=False, unique=True
    )

    tokens = models.JSONField(null=False)
    alphabet = models.JSONField(null=False)


class QueryTemplate(models.Model):
    """
    Single template definition (one-to-many QueryTemplateGrammar)
    """

    # pk: auto id
    name = models.TextField(null=False)
    is_active = models.BooleanField(null=False, default=True)

    display = models.TextField(null=True)
    data_connector = models.JSONField(null=True)
    data_filter_expressions = models.JSONField(null=True)
    structured_response_if_exists = models.BooleanField(null=True)
    structured_response_data_fields = models.JSONField(null=True)

    system_prompt = models.TextField(null=True)

    template_grammar = models.ForeignKey(
        QueryTemplateGrammar, on_delete=models.PROTECT, null=False
    )

    class Meta:
        unique_together = ("name", "template_grammar")
