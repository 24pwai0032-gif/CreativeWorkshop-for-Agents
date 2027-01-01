-- A web page says how browsers should show it and which program wrote it. Neither is part of the document,
-- and both would end up in the header of the Markdown file.
function Meta(meta)
  meta.viewport = nil
  meta.generator = nil
  return meta
end
