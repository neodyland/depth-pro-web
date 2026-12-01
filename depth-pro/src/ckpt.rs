use safetensors::{SafeTensorError, SafeTensors};

pub(crate) struct Checkpoint<'a> {
    st: SafeTensors<'a>,
    meta: Vec<(String, String)>,
}

pub type STResult<T> = Result<T, SafeTensorError>;

impl<'a> Checkpoint<'a> {
    pub fn from_bytes(b: &'a [u8]) -> STResult<Self> {
        let meta = SafeTensors::read_metadata(b)
            .ok()
            .and_then(|(_, m)| m.metadata().clone())
            .map(|m| m.into_iter().collect())
            .unwrap_or_default();
        Ok(Self {
            st: SafeTensors::<'a>::deserialize(b)?,
            meta,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&str> {
        self.meta
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn f32(&self, name: String) -> STResult<(Vec<f32>, Vec<usize>)> {
        let t = self.st.tensor(&name)?;
        Ok((
            t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            t.shape().to_vec(),
        ))
    }

    pub fn i8(&self, name: String) -> STResult<(Vec<i8>, Vec<usize>)> {
        let t = self.st.tensor(&name)?;
        Ok((
            t.data()
                .iter()
                .map(|c| i8::from_le_bytes([*c]).max(-127))
                .collect(),
            t.shape().to_vec(),
        ))
    }
}
