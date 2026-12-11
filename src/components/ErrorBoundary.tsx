import React from "react";
import { Button } from "@/components/ui/button";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorBoundaryProps {
    children: React.ReactNode;
    fallback?: React.ReactNode;
    region?: string;
}

interface ErrorBoundaryState {
    hasError: boolean;
    error: Error | null;
    errorInfo: React.ErrorInfo | null;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
    constructor(props: ErrorBoundaryProps) {
        super(props);
        this.state = { hasError: false, error: null, errorInfo: null };
    }

    static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
        return { hasError: true, error };
    }

    override componentDidCatch(error: Error, errorInfo: React.ErrorInfo): void {
        console.error(`ErrorBoundary (${this.props.region ?? "root"}) caught an error:`, error, errorInfo);
        this.setState({ errorInfo });
    }

    resetErrorBoundary = (): void => {
        this.setState({ hasError: false, error: null, errorInfo: null });
    };

    handleReload = (): void => {
        window.location.reload();
    };

    override render(): React.ReactNode {
        if (this.state.hasError) {
            if (this.props.fallback) {
                return this.props.fallback;
            }

            const title = this.props.region
                ? `${this.props.region} could not render`
                : "Something went wrong";
            const description = this.props.region
                ? "The rest of the workspace still works. Retry this section or reload the page."
                : "An unexpected error occurred. Retry or reload the page.";

            return (
                <div
                    role="alert"
                    className="flex min-h-[280px] flex-col items-center justify-center rounded-xl border border-border/70 bg-card p-8 text-center"
                >
                    <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-destructive/10">
                        <AlertTriangle className="h-6 w-6 text-destructive" aria-hidden="true" />
                    </div>
                    <h2 className="font-editorial text-xl font-medium text-foreground mb-2">
                        {title}
                    </h2>
                    <p className="text-sm text-muted-foreground mb-5 max-w-md leading-relaxed">
                        {description}
                    </p>
                    {process.env.NODE_ENV === "development" && this.state.error && (
                        <pre className="mb-5 max-w-full overflow-auto rounded-lg bg-muted p-4 text-left font-mono text-xs text-muted-foreground">
                            {this.state.error.toString()}
                            {this.state.errorInfo?.componentStack}
                        </pre>
                    )}
                    <div className="flex flex-wrap justify-center gap-3">
                        <Button variant="outline" onClick={this.resetErrorBoundary}>
                            <RefreshCw className="h-4 w-4" data-icon="inline-start" />
                            Retry section
                        </Button>
                        <Button onClick={this.handleReload}>
                            Reload page
                        </Button>
                    </div>
                </div>
            );
        }

        return this.props.children;
    }
}

export function withErrorBoundary<P extends object>(
    WrappedComponent: React.ComponentType<P>,
    fallback?: React.ReactNode,
    region?: string,
): React.FC<P> {
    return function WithErrorBoundaryWrapper(props: P) {
        return (
            <ErrorBoundary fallback={fallback} region={region}>
                <WrappedComponent {...props} />
            </ErrorBoundary>
        );
    };
}
