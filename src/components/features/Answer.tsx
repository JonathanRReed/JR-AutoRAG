import { useEffect, useSyncExternalStore, type ComponentType } from "react";
import type { AnswerProps } from "./AnswerMarkdown";

type Reader = ComponentType<AnswerProps>;
type State = { reader: Reader | null; failed: boolean };

/**
 * The Markdown reader is the largest part of the console, so it loads with the first
 * answer. Until it arrives, or if it can't be fetched because the server was rebuilt
 * or went away, the same words are shown as plain text. Each new answer tries again,
 * and a success also formats the answers already on the page.
 */
export function createAnswer(load: () => Promise<{ default: Reader }>) {
    let state: State = { reader: null, failed: false };
    let loading = false;
    const listeners = new Set<() => void>();
    const update = (next: State) => {
        state = next;
        for (const listener of listeners) listener();
    };
    const subscribe = (listener: () => void) => {
        listeners.add(listener);
        return () => void listeners.delete(listener);
    };
    const request = async () => {
        if (loading || state.reader) return;
        loading = true;
        try {
            update({ reader: (await load()).default, failed: false });
        } catch (error) {
            console.warn("The answer reader did not load; showing plain text.", error);
            update({ reader: null, failed: true });
        } finally {
            loading = false;
        }
    };

    return function Answer(props: AnswerProps) {
        const { reader: Reader, failed } = useSyncExternalStore(subscribe, () => state);
        useEffect(() => void request(), []);
        if (Reader) return <Reader {...props} />;
        return (
            <div className="max-w-[68ch] text-[15px] leading-[1.68]">
                <p className="whitespace-pre-wrap">{props.content}</p>
                {failed && <p className="mt-2 text-xs text-muted-foreground">Shown as plain text. Reload the page to see formatting and citation buttons.</p>}
            </div>
        );
    };
}

export const Answer = createAnswer(() => import("./AnswerMarkdown"));
