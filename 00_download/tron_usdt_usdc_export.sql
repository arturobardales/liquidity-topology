WITH token_transfers AS (
  SELECT
    block_number,
    transaction_hash,
    block_timestamp,
    -- Tron records topics and data in Hex format.
    -- Topic 0 is the event signature for "Transfer(address,address,uint256)"
    topics[SAFE_OFFSET(1)] AS raw_from_address,
    topics[SAFE_OFFSET(2)] AS raw_to_address,
    data AS raw_amount,

    -- Identify the token contract address
    CASE
      WHEN address = '0xa614f803b6fd780986a42c78ec9c7f77e6ded13c' THEN 'USDT'
      WHEN address = '0x3487b63d30b5b2c87fb7ffa8bcfade38eaac1abe' THEN 'USDC'
      ELSE 'UNKNOWN'
    END AS token_symbol
  FROM `bigquery-public-data.goog_blockchain_tron_mainnet_us.logs`
  WHERE address IN (
    '0xa614f803b6fd780986a42c78ec9c7f77e6ded13c', -- USDT TRC-20 Contract (TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t)
    '0x3487b63d30b5b2c87fb7ffa8bcfade38eaac1abe'  -- USDC TRC-20 Contract (TEkxiTehnzSmSe2XqrBj4w32RUN966rdz8)
  )
  -- Filter by the Transfer event signature topic
  AND topics[SAFE_OFFSET(0)] = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'
)
SELECT
  block_number,
  transaction_hash,
  block_timestamp,
  token_symbol,
  raw_from_address,
  raw_to_address,
  raw_amount
FROM token_transfers
