// Label text to one vector per label. Shared by the worker and the preset builder,
// so shipped preset vectors and typed labels are made the same way.
import { DIM, PAD_ID, TEXT_LEN } from "./config.mjs";
import { unit } from "./score.mjs";

export async function embedPhrase(ort, session, tokenizer, phrase, templates) {
  const ids = new BigInt64Array(templates.length * TEXT_LEN).fill(BigInt(PAD_ID));
  templates.forEach((t, row) => {
    const tokens = tokenizer.encode(t.replace("{}", phrase)).ids;
    // Keep the end marker when a long description has to be cut.
    const used = tokens.length > TEXT_LEN ? [...tokens.slice(0, TEXT_LEN - 1), tokens.at(-1)] : tokens;
    used.forEach((id, i) => { ids[row * TEXT_LEN + i] = BigInt(id); });
  });
  const input = new ort.Tensor("int64", ids, [templates.length, TEXT_LEN]);
  const { pooler_output: out } = await session.run({ input_ids: input });
  const mean = new Float32Array(DIM);
  for (let r = 0; r < templates.length; r++) unit(out.data.slice(r * DIM, (r + 1) * DIM)).forEach((x, i) => { mean[i] += x; });
  return unit(mean);
}
