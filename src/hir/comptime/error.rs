use crate::ast::Span;

/// Errors that can occur during comptime evaluation.
///
/// These are produced by `ComptimeEvalContext` and converted to
/// `Diagnostic::error` by the TypeChecker (with span/source context
/// and comptime traceback attached).
#[derive(Debug, Clone)]
pub enum ComptimeError {
    /// Step limit reached; possible infinite loop.
    /// Default limit is 10_000 steps, configurable via `set_step_limit()`.
    StepLimitExceeded,
    /// Division or remainder by zero.
    DivisionByZero,
    /// Integer overflow (trap policy) in a comptime expression.
    Overflow,
    /// Type mismatch in a comptime operation.
    TypeError(String),
    /// Assertion failed at compile time.
    AssertionFailed(String),
    /// Unknown identifier in comptime context.
    UnknownIdentifier(String),
    /// A runtime-only construct encountered in comptime context.
    NotComptimeAllowed(String),
    /// The expression cannot be evaluated at compile time (defer to runtime).
    Deferred,
    /// An internal comptime error.
    Internal(String),
    /// A comptime sandbox violation (e.g. calling @trusted/@io function).
    SandboxViolation(String),
    /// Memory limit exceeded during comptime evaluation.
    MemoryLimitExceeded(String),
}

impl std::fmt::Display for ComptimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ComptimeError::StepLimitExceeded => {
                write!(f, "comptime step limit exceeded (possible infinite loop)")
            }
            ComptimeError::DivisionByZero => write!(f, "division by zero in comptime expression"),
            ComptimeError::Overflow => write!(f, "integer overflow in comptime expression"),
            ComptimeError::TypeError(msg) => write!(f, "comptime type error: {}", msg),
            ComptimeError::AssertionFailed(msg) => write!(f, "comptime assertion failed: {}", msg),
            ComptimeError::UnknownIdentifier(name) => {
                write!(f, "unknown identifier in comptime: {}", name)
            }
            ComptimeError::NotComptimeAllowed(msg) => write!(f, "{}", msg),
            ComptimeError::Deferred => write!(f, "expression cannot be evaluated at compile time"),
            ComptimeError::Internal(msg) => write!(f, "internal comptime error: {}", msg),
            ComptimeError::SandboxViolation(msg) => {
                write!(f, "comptime sandbox violation: {}", msg)
            }
            ComptimeError::MemoryLimitExceeded(msg) => {
                write!(f, "comptime memory limit exceeded: {}", msg)
            }
        }
    }
}

impl ComptimeError {
    /// Structured diagnostic kind for this evaluation error (shared by the
    /// evaluator and the checker so comptime diagnostics stay lazy/localized).
    pub(crate) fn kind(&self) -> crate::diagnostics::kind::ComptimeErrorKind {
        use crate::diagnostics::kind::ComptimeErrorKind as K;
        match self {
            ComptimeError::StepLimitExceeded => K::StepLimitExceeded,
            ComptimeError::DivisionByZero => K::DivisionByZero,
            ComptimeError::Overflow => K::Overflow,
            ComptimeError::TypeError(s) => K::TypeError(std::sync::Arc::from(s.as_str())),
            ComptimeError::AssertionFailed(s) => K::AssertionFailed(std::sync::Arc::from(s.as_str())),
            ComptimeError::UnknownIdentifier(s) => K::UnknownIdentifier(std::sync::Arc::from(s.as_str())),
            ComptimeError::NotComptimeAllowed(s) => K::NotComptimeAllowed(std::sync::Arc::from(s.as_str())),
            ComptimeError::Deferred => K::Deferred,
            ComptimeError::Internal(s) => K::Internal(std::sync::Arc::from(s.as_str())),
            ComptimeError::SandboxViolation(s) => K::SandboxViolation(std::sync::Arc::from(s.as_str())),
            ComptimeError::MemoryLimitExceeded(s) => K::MemoryLimitExceeded(std::sync::Arc::from(s.as_str())),
        }
    }

    pub(crate) fn code(&self) -> &'static str {
        if matches!(self, ComptimeError::SandboxViolation(_)) {
            "E081"
        } else {
            "E080"
        }
    }

    /// Fatal kinds keep their fatal severity when rendered as diagnostics.
    pub(crate) fn is_fatal(&self) -> bool {
        matches!(
            self,
            ComptimeError::SandboxViolation(_) | ComptimeError::MemoryLimitExceeded(_)
        )
    }

    /// Create a `NotComptimeAllowed` error from a span context.
    pub fn not_allowed(msg: impl Into<String>) -> Self {
        ComptimeError::NotComptimeAllowed(msg.into())
    }

    /// Create a `TypeError` from a message.
    pub fn type_error(msg: impl Into<String>) -> Self {
        ComptimeError::TypeError(msg.into())
    }
}
