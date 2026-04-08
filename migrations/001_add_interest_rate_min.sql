ALTER TABLE loan_policies
ADD COLUMN IF NOT EXISTS interest_rate_min DOUBLE PRECISION;

UPDATE loan_policies
SET interest_rate_min = CASE
    WHEN interest_rate IS NULL OR BTRIM(interest_rate) = '' THEN NULL
    ELSE NULLIF(
        SUBSTRING(interest_rate FROM '([0-9]+(?:\.[0-9]+)?)'),
        ''
    )::DOUBLE PRECISION
END;

CREATE INDEX IF NOT EXISTS idx_loan_policies_loan_type_interest_rate_min
ON loan_policies (LOWER(loan_type), interest_rate_min);

-- Optional future extension:
-- ALTER TABLE loan_policies
-- ADD COLUMN IF NOT EXISTS interest_rate_max DOUBLE PRECISION;
