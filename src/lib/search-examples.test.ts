import { expect, test } from "bun:test";
import { parseSearchExamples } from "./search-examples";

const docs = ["old", "new"].map(id => ({ id, title: id + ".pdf", text: "", metadata: {} }));
const cases = Array.from({ length: 6 }, (_, i) => ({ question: `Question ${i}`, expected_source_ids: [docs[i % 2]!.id] }));

test("import splits unlabeled partitions deterministically and preserves explicit validation", () => {
    const examples = parseSearchExamples(JSON.stringify({ cases }), docs);
    expect(examples.map(row => row.validation)).toEqual([false, false, false, false, true, true]);
    const reversed = examples.reverse();
    expect(parseSearchExamples(JSON.stringify({ examples: reversed }), docs)).toEqual(reversed);
});

test("file titles must be unique and multi-source labels are never silently dropped", () => {
    const byTitle = JSON.stringify(cases.map(({ question }) => ({ question, document_title: "old.pdf" })));
    expect(parseSearchExamples(byTitle, docs)[0]?.document_id).toBe("old");
    expect(() => parseSearchExamples(byTitle, [...docs, docs[0]!])).toThrow("Row 1");
    expect(() => parseSearchExamples(JSON.stringify([...cases, { question: "Both", expected_source_ids: ["old", "new"] }]), docs)).toThrow("Row 7");
    expect(() => parseSearchExamples(JSON.stringify(cases), [])).toThrow("Row 1");
});
