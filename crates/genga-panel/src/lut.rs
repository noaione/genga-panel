use crate::frame::Frame;

pub(crate) enum LookupTable {
    U8(Box<[u8; 256]>),
    U16(Vec<u16>),
}

impl LookupTable {
    pub(crate) fn apply(&self, frame: &mut Frame) {
        match self {
            Self::U8(table) => frame.map_u8(table),
            Self::U16(table) => frame.map_u16(table),
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn words(&self) -> Vec<u32> {
        match self {
            Self::U8(table) => table.iter().copied().map(u32::from).collect(),
            Self::U16(table) => table.iter().copied().map(u32::from).collect(),
        }
    }
}
