//! WebGPU resource usage scopes and compatible usage lists.

use ipc_messages::webgpu::ObjectId;

/// An internal usage of a subresource.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Usage {
    Input,
    Constant,
    Storage,
    StorageRead,
    Attachment,
    AttachmentRead,
}

impl Usage {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Constant => "constant",
            Self::Storage => "storage",
            Self::StorageRead => "storage-read",
            Self::Attachment => "attachment",
            Self::AttachmentRead => "attachment-read",
        }
    }
}

/// A buffer or a texture subresource identified by its texture aspect.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Subresource {
    Buffer(ObjectId),
    Texture {
        texture: ObjectId,
        aspect: &'static str,
    },
}

impl Subresource {
    pub(super) fn object_id(self) -> ObjectId {
        match self {
            Self::Buffer(id) | Self::Texture { texture: id, .. } => id,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Buffer(_) => "buffer",
            Self::Texture { aspect, .. } => aspect,
        }
    }
}

/// A map from subresource to the list of internal usages recorded for it.
#[derive(Clone, Default)]
pub(super) struct UsageScope {
    entries: Vec<(Subresource, Usage)>,
}

impl UsageScope {
    pub(super) fn add(&mut self, subresource: Subresource, usage: Usage) {
        self.entries.push((subresource, usage));
    }

    pub(super) fn merge(&mut self, other: &UsageScope) {
        self.entries.extend_from_slice(&other.entries);
    }

    pub(super) fn entries(&self) -> &[(Subresource, Usage)] {
        &self.entries
    }

    /// <https://www.w3.org/TR/webgpu/#usage-scope-validation>
    pub(super) fn passes_validation(&self) -> bool {
        for (index, (subresource, _)) in self.entries.iter().enumerate() {
            if self.entries[..index]
                .iter()
                .any(|(earlier, _)| earlier == subresource)
            {
                continue;
            }
            let usages: Vec<Usage> = self
                .entries
                .iter()
                .filter(|(candidate, _)| candidate == subresource)
                .map(|(_, usage)| *usage)
                .collect();
            if !compatible_usage_list(&usages) {
                return false;
            }
        }
        true
    }
}

/// <https://www.w3.org/TR/webgpu/#compatible-usage-list>
pub(super) fn compatible_usage_list(usages: &[Usage]) -> bool {
    let read_only = usages.iter().all(|usage| {
        matches!(
            usage,
            Usage::Input | Usage::Constant | Usage::StorageRead | Usage::AttachmentRead
        )
    });
    let storage = usages.iter().all(|usage| *usage == Usage::Storage);
    let attachment = usages.iter().all(|usage| *usage == Usage::Attachment);
    read_only || storage || attachment
}
