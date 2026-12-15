import type { DocumentOut, SearchExample } from "@/types";

// Accept the optimizer request or a single-source golden set. Never silently
// choose between files with the same title or discard additional labels.
export function parseSearchExamples(text: string, documents: DocumentOut[]): SearchExample[] {
    let value;
    try {
        value = JSON.parse(text);
    } catch {
        throw new Error("Choose a valid JSON file.");
    }
    const rows = Array.isArray(value) ? value : value?.examples ?? value?.cases;
    if (!Array.isArray(rows) || rows.length < 4 || rows.length > 50) {
        throw new Error("Import 4 to 50 questions.");
    }
    const explicitSplit = rows.some(row => row?.validation !== undefined);
    const split = rows.length - Math.max(2, Math.ceil(rows.length / 3));
    const examples = rows.map((row, index) => {
        const error = (message: string) => new Error(`Row ${index + 1}. ${message}`);
        if (typeof row?.question !== "string" || !row.question.trim() || row.question.length > 1000) {
            throw error("Enter a question of up to 1,000 characters.");
        }
        if (row.validation !== undefined && typeof row.validation !== "boolean") {
            throw error("Set validation to true or false.");
        }
        if (row.expected_answer_points !== undefined && (!Array.isArray(row.expected_answer_points) ||
            row.expected_answer_points.length > 12 || row.expected_answer_points.some((p: unknown) =>
                typeof p !== "string" || !p.trim() || p.length > 500))) {
            throw error("Use up to 12 short answer points.");
        }
        const ids = row.expected_source_ids ?? (row.document_id ? [row.document_id] : []);
        if (!Array.isArray(ids) || ids.length > 1 || (ids.length && row.document_title)) {
            throw error("Choose one expected file.");
        }
        const matches = documents.filter(doc => ids.length ? doc.id === ids[0] : doc.title === row.document_title);
        if (matches.length !== 1) throw error("Match one indexed file by ID or unique title.");
        return {
            question: row.question.trim(),
            ...(row.expected_answer_points?.length && { expected_answer_points: row.expected_answer_points }),
            document_id: matches[0]!.id,
            validation: explicitSplit ? row.validation === true : index >= split,
        };
    });
    const validation = examples.filter(row => row.validation).length;
    if (Math.min(validation, rows.length - validation) < 2) {
        throw new Error("Include at least two questions in each set.");
    }
    return examples;
}
